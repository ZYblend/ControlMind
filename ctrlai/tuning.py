"""Bounded controller tuning around a model-suggested or DC-normalized gain."""
from dataclasses import dataclass

import control as ct
import numpy as np

from .harness import Assessment, Requirements, _check, validate
from .policy import propose
from .optimizers import P_ONLY, proportional, proposals
from .tracking import Tracking, tracking
from .chirp import sweep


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
    controller: ct.TransferFunction | Tracking
    metrics: Assessment
    score: float
    noise_gain: float | None
    loop: ct.TransferFunction
    response: Tracking | None
    plant: ct.TransferFunction
    Q: np.ndarray | None = None
    R: float | None = None

    def chirp(self, low, high):
        """Sweep the actuator return ratio with the reference path disconnected."""
        return sweep(self.loop, low, high)

    @property
    def disturbance(self):
        """Transfer from additive actuator disturbance to output."""
        return self.plant * ct.feedback(1, self.loop)


@dataclass(frozen=True)
class Tuning:
    best: Candidate | None
    trials: tuple[Candidate, ...]
    seed_source: str
    optimizer: str

    @property
    def status(self):
        if not self.trials:
            return "outside_training_scope"
        return "accepted" if self.best else "no_verified_candidate"

    @property
    def pareto(self):
        """Passing designs undominated in error, settling, overshoot and noise gain."""
        feasible = [c for c in self.trials if not c.metrics.issues]
        costs = np.array([[c.metrics.step_error, c.metrics.settling_s,
                           c.metrics.overshoot, c.noise_gain or 0.] for c in feasible])
        return tuple(c for c, row in zip(feasible, costs)
                     if not np.any(np.all(costs <= row, axis=1) & np.any(costs < row, axis=1)))


FAMILIES = ("P", "PI", "PD", "PID", "LEAD", "LAG", "LEAD_LAG")


def _controller(kind, kp, rate, point):
    s = ct.tf("s")
    if kind == "P":
        return ct.tf([kp], [1])
    zero = rate * 10**(2 * point[1] - 1)
    if kind in ("LEAD", "LAG", "LEAD_LAG"):
        ratio = 2 * 10**point[2]
        lead = (1 + s / zero) / (1 + s / (zero * ratio))
        if kind == "LEAD":
            return kp * lead
        low = zero / (2 * 10**point[3])
        lag = (1 + s / low) / (1 + s / (low / (2 * 10**point[4])))
        if kind == "LAG":
            return kp * lag
        return kp * lead * lag
    if kind == "PI":
        return kp * (1 + zero / s)
    if kind == "PID":
        corner = rate * 10**(2 * point[2])
        return kp * (1 + zero / s + (s / corner) / (1 + s / (10 * corner)))
    return kp * (1 + (s / zero) / (1 + s / (10 * zero)))


STATE_FAMILIES = ("LQR", "LQI")


def _transfer(model):
    """Preserve structural relative degree when ss2tf leaves roundoff zeros."""
    if not isinstance(model, ct.StateSpace):
        return model
    if not model.issiso() or model.dt != 0 or model.D.item() != 0:
        raise ValueError("Expected a strictly proper continuous SISO model")
    tf = ct.tf(model)
    vector = model.B
    for degree in range(1, model.nstates + 1):
        if (model.C @ vector).item() != 0:
            count = model.nstates + 1 - degree
            return ct.tf(tf.num[0][0][-count:], tf.den[0][0])
        vector = model.A @ vector
    raise ValueError("Plant has no input-output coupling")


def _state_loop(p, response):
    # Break at the plant input. z' = -Cx when the reference is held at zero.
    a, b, k = p.A, p.B, response.K
    if response.Ki is not None:
        a = np.block([[a, np.zeros((p.nstates, 1))], [-p.C, np.zeros((1, 1))]])
        b = np.vstack((b, [[0.]]))
        k = np.hstack((k, [[response.Ki]]))
    return ct.tf(ct.ss(a, b, k, 0))


def tune(plant, kind, requirements=Requirements(), *, budget=24, objectives=Objectives(),
         optimizer="auto", feedforward=None, Q=None, R=None):
    """Select a proposal method independently of scoring and tracking."""
    return _tune(plant, kind, requirements, budget=budget, objectives=objectives,
                 optimizer=optimizer, feedforward=feedforward, Q=Q, R=R)


def _tune(plant, kind, requirements, *, budget, objectives, optimizer="auto",
          feedforward=None, Q=None, R=None, initial_factor=None, previous=None):
    state = kind in STATE_FAMILIES
    if not state and kind not in FAMILIES:
        raise ValueError(f"Choose one of {FAMILIES + STATE_FAMILIES}")
    if type(budget) is not int or budget < 1:
        raise ValueError("Expected a positive integer budget")
    if state and not isinstance(plant, ct.StateSpace):
        raise ValueError("State feedback requires a state-space plant")
    if not state and (Q is not None or R is not None):
        raise ValueError("State costs apply only to LQR/LQI")
    if state and objectives.noise_gain:
        raise ValueError("State sensor noise requires a separate sensor model")
    if optimizer == "auto":
        optimizer = "riccati" if state and R is not None else "halton"
    if not (optimizer in ("halton", "surrogate") or (kind == "P" and optimizer in P_ONLY)
            or (state and optimizer == "riccati")):
        raise ValueError(f"Unsupported optimizer {optimizer} for {kind}")
    p = _transfer(plant)
    validate(p)
    rate = min(abs(p.poles()))
    trials = list(previous.trials) if previous else []

    def points(dimensions, count):
        # The first four surrogate proposals are deterministic. Replay their
        # coordinates to resume a pilot without repeating its evaluations.
        offset = len(trials)
        for i, point in enumerate(proposals(dimensions, count + offset, optimizer, trials)):
            if i >= offset:
                yield point

    def record(controller, gain, metrics=None, q=None, r=None):
        if state:
            response = controller
            loop = _state_loop(plant, response)
            noise = None
        else:
            loop = p * controller
            noise = float(abs(controller.num[0][0][0] / controller.den[0][0][0]) * p.dcgain())
            response = None
            if np.all(ct.feedback(loop).poles().real < -1e-9):
                response = tracking(p, controller, feedforward=feedforward)
        if metrics is None:
            closed = response.output if response is not None else None
            metrics = _check(loop, gain, requirements, closed=closed)
        score = np.inf
        if not metrics.issues:
            score = (objectives.error * metrics.step_error
                     + objectives.settling * rate * metrics.settling_s
                     + objectives.overshoot * metrics.overshoot
                     + objectives.noise_gain * (noise or 0.))
        trials.append(Candidate(kind, controller, metrics, float(score), noise,
                                loop, response, p, q, r))
        return metrics

    if optimizer in P_ONLY:
        source = optimizer if optimizer in ("grid", "rl") else "mlp"

        def evaluate(_, gain, req):
            return record(ct.tf([gain], [1]), gain)

        historic = proportional(p, requirements, budget, optimizer,
                                evaluate if feedforward is not None else None)
        if feedforward is None:
            for m in historic or ():
                record(ct.tf([m.gain], [1]), m.gain, m)
    elif state:
        source = "state_cost"
        size = plant.nstates + int(kind == "LQI")
        base = np.eye(size) if Q is None else np.atleast_2d(np.asarray(Q, float))
        penalty = np.atleast_2d(np.asarray(1. if R is None else R, float))
        if penalty.shape != (1, 1):
            raise ValueError("Expected scalar R")
        count = 1 if optimizer == "riccati" else budget
        if base.shape != (size, size):
            raise ValueError(f"Expected Q with shape {(size, size)}")
        for point in points(size + 1, count):
            scale = np.diag(10**(2 * point[:-1] - 1))
            q = scale @ base @ scale
            r = float(penalty.item() * 10**(4 * point[-1] - 2))
            model = tracking(plant, kind, Q=q, R=r, feedforward=feedforward)
            record(model, None, q=q, r=r)
    else:
        seed = propose(p, requirements)
        source = "mlp" if seed is not None else "dc"
        center = seed if seed is not None else 2 / p.dcgain()
        if initial_factor is not None:
            source = "strategy"
            center = initial_factor * np.sqrt(10) / p.dcgain()
        dims = {"P": 1, "PI": 2, "PD": 2, "PID": 3, "LEAD": 3, "LAG": 5, "LEAD_LAG": 5}
        for point in points(dims[kind], budget):
            kp = float(center * 10**(3 * point[0] - 2))
            record(_controller(kind, kp, rate, point), kp)
    best = min((c for c in trials if not c.metrics.issues), key=lambda c: c.score, default=None)
    return Tuning(best, tuple(trials), source, optimizer)


@dataclass(frozen=True)
class Recommendation:
    runs: dict[str, Tuning]
    ranked: tuple[Candidate, ...]

    @property
    def best(self):
        return self.ranked[0] if self.ranked else None


def recommend(plant, requirements=Requirements(), *, kinds=None, budget_per_kind=24,
              objectives=Objectives(), feedforward=None, optimizers=None):
    """Compare families. Supply physical state coordinates to include state feedback."""
    available = FAMILIES + STATE_FAMILIES if isinstance(plant, ct.StateSpace) else FAMILIES
    kinds = available if kinds is None else tuple(kinds)
    if not kinds or len(set(kinds)) != len(kinds) or any(k not in available for k in kinds):
        raise ValueError(f"Provide a nonempty selection of distinct families from {available}")
    methods = optimizers or {}
    if set(methods).difference(kinds):
        raise ValueError("Optimizer supplied for an unselected family")
    runs = {k: tune(plant, k, requirements, budget=budget_per_kind, objectives=objectives,
                    feedforward=feedforward, optimizer=methods.get(k, "auto")) for k in kinds}
    ranked = sorted((r.best for r in runs.values() if r.best is not None), key=lambda c: c.score)
    return Recommendation(runs, tuple(ranked))
