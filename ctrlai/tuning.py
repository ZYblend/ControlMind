"""Bounded controller tuning around a model-suggested or DC-normalized gain."""
from dataclasses import dataclass

import control as ct
import numpy as np
from scipy.stats import qmc

from .harness import Assessment, Requirements, _check, validate
from .policy import propose


@dataclass(frozen=True)
class Candidate:
    kind: str
    controller: ct.TransferFunction
    metrics: Assessment
    score: float


@dataclass(frozen=True)
class Tuning:
    best: Candidate | None
    trials: tuple[Candidate, ...]
    seed_source: str


def _controller(kind, kp, rate, point):
    s = ct.tf("s")
    zero = rate * 10**(2 * point[1] - 1)
    if kind == "PI":
        return kp * (1 + zero / s)
    return kp * (1 + (s / zero) / (1 + s / (10 * zero)))


def tune(plant, kind, requirements=Requirements(), *, budget=24):
    """Evaluate PI or filtered PD. Only passing trials can be selected."""
    validate(plant)
    if kind not in ("PI", "PD"):
        raise ValueError("Expected PI or PD")
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive integer budget")
    seed = propose(plant, requirements)
    source = "mlp" if seed is not None else "dc"
    center = seed if seed is not None else 2 / plant.dcgain()
    rate = min(abs(plant.poles()))
    points = qmc.Halton(2, scramble=False).random(budget)
    points[0] = .5
    trials = []
    for point in points:
        kp = float(center * 10**(3 * point[0] - 2))
        controller = _controller(kind, kp, rate, point)
        m = _check(plant * controller, kp, requirements)
        score = np.inf if m.issues else m.step_error + .05 * rate * m.settling_s
        trials.append(Candidate(kind, controller, m, float(score)))
    best = min((c for c in trials if not c.metrics.issues), key=lambda c: c.score, default=None)
    return Tuning(best, tuple(trials), source)
