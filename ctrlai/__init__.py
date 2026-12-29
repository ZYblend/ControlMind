"""ControlMind public API."""
from dataclasses import dataclass

from .harness import Assessment, Requirements, assess
from .tracking import Tracking, tracking
from .tuning import (tune, Candidate, Tuning, Objectives, recommend,
                     Recommendation, FAMILIES, STATE_FAMILIES)
from .chirp import sweep


@dataclass(frozen=True)
class Result:
    status: str
    best: Assessment | None
    trials: tuple[Assessment, ...]


def design(plant, requirements=Requirements(), *, controller=None, optimizer=None,
           policy=None, budget=21, objectives=None, feedforward=None, Q=None, R=None):
    """Specify controller or optimizer for unified Tuning results. Legacy P calls return Result."""
    legacy = (controller is None and optimizer is None and objectives is None
              and feedforward is None and Q is None and R is None)
    if policy is not None and optimizer is not None:
        raise ValueError("Choose either policy or optimizer")
    method = policy if policy is not None else optimizer
    if method is None:
        method = "grid" if legacy else "auto"
    weights = Objectives(settling=0) if legacy else (objectives or Objectives())
    run = tune(plant, "P" if controller is None else controller, requirements,
               budget=budget, objectives=weights, optimizer=method,
               feedforward=feedforward, Q=Q, R=R)
    if not legacy:
        return run
    return Result(run.status, run.best.metrics if run.best else None,
                  tuple(c.metrics for c in run.trials))
from .representation import encode, Representation
from .strategy import prioritize, Strategy
from .autonomy import automatic, Plan
from .measurements import analyze, Spectrum
from .diagnostics import diagnose, Finding, Diagnosis
from .experiments import plan_experiment, Experiment
