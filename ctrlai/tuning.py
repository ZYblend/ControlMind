"""Bounded controller tuning around a model-suggested or DC-normalized gain."""
from dataclasses import dataclass

import control as ct
import numpy as np
from scipy.stats import qmc

from .harness import Assessment, Requirements, _check, validate
from .policy import propose


@dataclass(frozen=True)
class Objectives:
    error: float = 1.0
    settling: float = .05
    overshoot: float = 0.0
    noise_gain: float = 0.0

    def __post_init__(self):
        values = np.array([self.error, self.settling, self.overshoot, self.noise_gain])
        if not np.isfinite(values).all() or min(values) < 0 or max(values) == 0:
            raise ValueError("Use finite nonnegative weights with at least one positive weight")


@dataclass(frozen=True)
class Candidate:
    kind: str
    controller: ct.TransferFunction
    metrics: Assessment
    score: float
    noise_gain: float


@dataclass(frozen=True)
class Tuning:
    best: Candidate | None
    trials: tuple[Candidate, ...]
    seed_source: str

    @property
    def pareto(self):
        """Passing designs undominated in error, settling, overshoot and noise gain."""
        feasible = [c for c in self.trials if not c.metrics.issues]
        costs = np.array([[c.metrics.step_error, c.metrics.settling_s,
                           c.metrics.overshoot, c.noise_gain] for c in feasible])
        return tuple(c for c, row in zip(feasible, costs)
                     if not np.any(np.all(costs <= row, axis=1) & np.any(costs < row, axis=1)))


FAMILIES = ("P", "PI", "PD", "PID", "LEAD", "LAG", "LEAD_LAG")


def _controller(kind, kp, rate, point):
    s = ct.tf("s")
    zero = rate * 10**(2 * point[1] - 1)
    if kind == "P":
        return ct.tf([kp], [1])
    if kind in ("LEAD", "LAG", "LEAD_LAG"):
        ratio = 2 * 10**point[2]
        lead = (1 + s / zero) / (1 + s / (zero * ratio))
        low = zero / (2 * 10**point[3])
        lag = (1 + s / low) / (1 + s / (low / (2 * 10**point[4])))
        if kind == "LEAD":
            return kp * lead
        if kind == "LAG":
            return kp * lag
        return kp * lead * lag
    if kind == "PI":
        return kp * (1 + zero / s)
    if kind == "PID":
        corner = rate * 10**(2 * point[2])
        return kp * (1 + zero / s + (s / corner) / (1 + s / (10 * corner)))
    return kp * (1 + (s / zero) / (1 + s / (10 * zero)))


def tune(plant, kind, requirements=Requirements(), *, budget=24, objectives=Objectives()):
    """Evaluate one controller family. Only passing trials can be selected."""
    validate(plant)
    if kind not in FAMILIES:
        raise ValueError(f"Choose one of {FAMILIES}")
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive integer budget")
    seed = propose(plant, requirements)
    source = "mlp" if seed is not None else "dc"
    center = seed if seed is not None else 2 / plant.dcgain()
    rate = min(abs(plant.poles()))
    points = qmc.Halton(5, scramble=False).random(budget)
    points[0] = .5
    trials = []
    for point in points:
        kp = float(center * 10**(3 * point[0] - 2))
        controller = _controller(kind, kp, rate, point)
        m = _check(plant * controller, kp, requirements)
        # High-frequency controller gain normalized by plant DC gain.
        noise = float(abs(controller.num[0][0][0] / controller.den[0][0][0]) * plant.dcgain())
        score = np.inf
        if not m.issues:
            score = (objectives.error * m.step_error + objectives.settling * rate * m.settling_s
                     + objectives.overshoot * m.overshoot + objectives.noise_gain * noise)
        trials.append(Candidate(kind, controller, m, float(score), noise))
    best = min((c for c in trials if not c.metrics.issues), key=lambda c: c.score, default=None)
    return Tuning(best, tuple(trials), source)


@dataclass(frozen=True)
class Recommendation:
    runs: dict[str, Tuning]
    ranked: tuple[Candidate, ...]

    @property
    def best(self):
        return self.ranked[0] if self.ranked else None


def recommend(plant, requirements=Requirements(), *, kinds=FAMILIES,
              budget_per_kind=24, objectives=Objectives()):
    """Rank each family's best passing candidate, preserving caller order on ties."""
    kinds = tuple(kinds)
    if not kinds or len(set(kinds)) != len(kinds) or any(k not in FAMILIES for k in kinds):
        raise ValueError(f"Provide a nonempty selection of distinct families from {FAMILIES}")
    runs = {k: tune(plant, k, requirements, budget=budget_per_kind, objectives=objectives)
            for k in kinds}
    ranked = sorted((r.best for r in runs.values() if r.best is not None), key=lambda c: c.score)
    return Recommendation(runs, tuple(ranked))
