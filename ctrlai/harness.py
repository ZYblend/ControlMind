"""Continuous SISO, positive proportional gain, unity negative feedback."""
from dataclasses import dataclass

import control as ct
import numpy as np


@dataclass(frozen=True)
class Requirements:
    min_phase_deg: float = 50
    max_overshoot: float = 0.10

    def __post_init__(self):
        if not (0 < self.min_phase_deg < 180 and 0 <= self.max_overshoot <= 1):
            raise ValueError("Expected degrees in (0,180) and overshoot fraction in [0,1]")


@dataclass(frozen=True)
class Assessment:
    gain: float | None
    phase_deg: float | None
    crossover_rad_s: float | None
    overshoot: float | None
    step_error: float | None
    issues: tuple[str, ...]
    settling_s: float | None = None


def validate(plant):
    if not (isinstance(plant, ct.TransferFunction) and plant.issiso() and plant.dt == 0):
        raise ValueError("Supply a continuous SISO transfer function")
    poles, zeros = plant.poles(), plant.zeros()
    if not (1 <= len(poles) <= 4 and len(zeros) < len(poles)
            and np.all(poles.real < 0) and np.all(zeros.real < 0)
            and np.isfinite(plant.dcgain()) and plant.dcgain() > 0):
        raise ValueError("Expected stable minimum-phase strictly proper order 1–4 with positive DC gain")


def assess(plant, gain, requirements=Requirements()):
    validate(plant)
    if not np.isfinite(gain) or gain <= 0:
        raise ValueError("Gain must be positive and finite")
    return _check(plant * float(gain), gain, requirements)


def _check(loop, gain, requirements, *, closed=None):
    if closed is None:
        closed = ct.feedback(loop)
    if not np.all(closed.poles().real < -1e-9):
        return Assessment(gain, None, None, None, None, ("unstable_or_marginal",))
    _, pm, _, _, wc, _ = ct.stability_margins(loop, returnall=True)
    issues = []
    phase = frequency = None
    if len(pm) and np.all(np.isfinite(pm)):
        i = np.argmin(pm)
        phase, frequency = float(pm[i]), float(wc[i])
        if phase < requirements.min_phase_deg:
            issues.append("phase_margin")
    else:
        issues.append("no_measurable_crossover")
    final = float(closed.dcgain())
    if not np.isfinite(final) or final <= 0:
        return Assessment(gain, phase, frequency, None, None, (*issues, "nonpositive_tracking_gain"))
    t, y = ct.step_response(closed, timepts_num=2000)
    if not np.all(np.isfinite(y)) or abs(y[-1] - final) > 0.02 * final:
        return Assessment(gain, phase, frequency, None, None, (*issues, "unresolved_step"))
    overshoot = max(0., float(np.max(y)) / final - 1)
    if overshoot > requirements.max_overshoot:
        issues.append("overshoot")
    outside = np.flatnonzero(abs(y - final) > .02 * final)
    settling = float(t[outside[-1] + 1]) if outside.size else 0.0
    return Assessment(gain, phase, frequency, overshoot, abs(1 - final), tuple(issues), settling)
