from dataclasses import dataclass

import numpy as np

from .harness import Assessment, Requirements, assess, validate
from .policy import propose
from .sequential import search
from .rl import search_rl


@dataclass(frozen=True)
class Result:
    status: str
    best: Assessment | None
    trials: tuple[Assessment, ...]


def design(plant, requirements=Requirements(), *, policy="grid", budget=21):
    """Minimize unit-step error among evaluated candidates meeting both limits."""
    validate(plant)
    if not isinstance(budget, int) or budget < 1:
        raise ValueError("Expected a positive integer budget")
    if policy in ("sequential", "bisection", "rl"):
        trials = (search_rl(plant, requirements, budget) if policy == "rl"
                  else search(plant, requirements, budget, learned=policy == "sequential"))
        if trials is None:
            return Result("outside_training_scope", None, ())
    else:
        dc = float(plant.dcgain())
        if policy == "grid":
            gains = np.geomspace(1.01, 100, budget) / dc
        elif policy == "mlp":
            seed = propose(plant, requirements)
            if seed is None:
                return Result("outside_training_scope", None, ())
            offsets = [0] + [(-1)**i * ((i+1)//2) for i in range(1, budget)]
            gains = np.clip(seed * 1.15**np.array(offsets), 1.01/dc, 100/dc)
        else:
            raise ValueError("Unknown policy")
        trials = tuple(assess(plant, k, requirements) for k in dict.fromkeys(map(float, gains)))
    best = min((a for a in trials if not a.issues), key=lambda a: a.step_error, default=None)
    return Result("accepted" if best else "no_verified_candidate", best, trials)
from .tuning import tune, Candidate, Tuning, Objectives
from .tuning import recommend, Recommendation, FAMILIES
