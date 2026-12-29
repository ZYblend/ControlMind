"""Budgeted family search with logged decisions and deterministic acceptance."""
from dataclasses import dataclass

from .strategy import prioritize
from .harness import Requirements
from .tuning import FAMILIES, STATE_FAMILIES, Objectives, Recommendation, _tune
import control as ct


@dataclass(frozen=True)
class Plan:
    status: str
    recommendation: Recommendation
    history: tuple[str, ...]
    evaluations: int

    @property
    def best(self):
        return self.recommendation.best


def automatic(plant, requirements=Requirements(), *, budget=36, kinds=None,
              objectives=Objectives(), feedforward=None, target_score=None):
    """Screen families, verify proposals, then refine promising designs within one budget."""
    import numpy as np
    if type(budget) is not int or budget < 1:
        raise ValueError("Use a positive integer budget")
    if target_score is not None and (not np.isfinite(target_score) or target_score < 0):
        raise ValueError("Use a finite nonnegative stopping target")
    allowed = FAMILIES + STATE_FAMILIES if isinstance(plant, ct.StateSpace) else FAMILIES
    kinds = allowed if kinds is None else tuple(kinds)
    if not kinds or len(set(kinds)) != len(kinds) or not set(kinds).issubset(allowed):
        raise ValueError("Select distinct supported families")
    if objectives.noise_gain and set(kinds).intersection(STATE_FAMILIES):
        raise ValueError("Choose classical families for scalar noise gain")
    classical = [k for k in kinds if k in FAMILIES]
    suggestions = prioritize(plant, requirements, kinds=classical) if classical and feedforward is None else ()
    seeds = {s.kind:s.gain_factor for s in suggestions}
    order = list(seeds) + [k for k in kinds if k not in seeds]
    history = ["learned_priority" if seeds else "caller_order"]
    runs = {}
    count = 0
    for kind in order:
        remaining = budget-count
        if not remaining:
            break
        # Reconsider unsuccessful families quickly. Reserve a second round for refinement.
        size = min(remaining, 4, max(2, budget // (2*len(order))))
        run = _tune(plant, kind, requirements, budget=size, objectives=objectives,
                   optimizer="surrogate", feedforward=feedforward, initial_factor=seeds.get(kind))
        runs[kind] = run
        count += len(run.trials)
        history.append(f"{kind} {run.status} {len(run.trials)}")
        if target_score is not None and run.best and run.best.score <= target_score:
            break
    else:
        viable = sorted((k for k in order if runs[k].best),key=lambda k:runs[k].best.score)
        shortlist = viable[:2] or order
        for i,kind in enumerate(shortlist):
            size = (budget-count)//(len(shortlist)-i)
            if size < 1:
                continue
            run = _tune(plant, kind, requirements, budget=size, objectives=objectives,
                       feedforward=feedforward, optimizer="surrogate", initial_factor=seeds.get(kind), previous=runs[kind])
            runs[kind] = run
            count += size
            history.append(f"refine {kind} {run.status} {size}")
            if target_score is not None and run.best and run.best.score <= target_score:
                break
    ranked = tuple(sorted((r.best for r in runs.values() if r.best), key=lambda c:c.score))
    return Plan("accepted" if ranked else "no_verified_candidate",
                Recommendation(runs, ranked), tuple(history), count)
