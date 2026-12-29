"""Fixed-grid, masked dynamical system representation."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .tuning import _transfer
from .harness import validate

OMEGA = np.geomspace(.01, 100, 48)
TIMES = np.geomspace(.001, 100, 40)
ENCODER = Path(__file__).with_name("encoder.npz")


@dataclass(frozen=True)
class Representation:
    embedding: np.ndarray
    views: tuple[str, ...]
    coverage: float
    warnings: tuple[str, ...]


def _structure(poles, dc):
    rates = np.abs(poles)
    return np.array([len(poles), np.log(dc), np.log(rates.min()), np.log(rates.max()),
                     np.min(-poles.real / rates), np.mean(np.log(rates))])


def _signals(response, step):
    return np.r_[np.log(np.maximum(abs(response), 1e-12)), np.cos(np.angle(response)),
                 np.sin(np.angle(response)), np.arcsinh(step)]


def _interpolate(pair, grid, complex_values=False):
    if pair is None:
        return np.full(len(grid), np.nan, dtype=complex if complex_values else float)
    axis, values = pair
    axis = np.asarray(axis, float)
    values = np.asarray(values, complex if complex_values else float)
    if (axis.ndim != 1 or len(axis) < 2 or values.shape != axis.shape or
            not np.isfinite(axis).all() or not np.isfinite(values).all() or
            np.any(np.diff(axis) <= 0) or axis[0] < 0 or (complex_values and axis[0] == 0)):
        raise ValueError("Expected finite samples on a strictly increasing physical axis")
    return np.interp(grid, axis, values, left=np.nan, right=np.nan)


def encode(plant=None, *, frequency=None, step=None, view="hybrid"):
    """Encode a model or (rad/s, complex gain) and/or (seconds, unit-step output)."""
    if view not in ("hybrid", "structure", "response"):
        raise ValueError("Unknown view")
    structure = np.full(6, np.nan)
    warnings = []
    if plant is not None:
        if frequency is not None or step is not None:
            raise ValueError("Provide a model or observations separately")
        p = _transfer(plant)
        validate(p)
        poles = p.poles()
        if len(p.zeros()) or np.min(abs(poles)) < .1 or np.max(abs(poles)) > 10 or not .1 <= p.dcgain() <= 10:
            warnings.append("outside_training_range")
        if view != "response":
            structure = _structure(poles, p.dcgain())
        if view != "structure":
            from scipy.linalg import expm
            import control as ct
            ss = ct.ss(p)
            equilibrium = np.linalg.solve(-ss.A, ss.B)
            step = TIMES, np.array([(ss.C @ (equilibrium - expm(ss.A*t) @ equilibrium)).item()
                                    for t in TIMES])
            frequency = OMEGA, p(1j*OMEGA)
    elif view == "structure":
        raise ValueError("Structural features need a plant")
    f = _interpolate(frequency, OMEGA, True)
    y = _interpolate(step, TIMES)
    values = np.r_[structure, _signals(f, y)]
    present = np.isfinite(values)
    views = tuple(name for name, arr in (("structure", structure), ("frequency", f), ("step", y))
                  if np.any(np.isfinite(arr)))
    if not views:
        raise ValueError("No samples overlap the encoder grids")
    coverage = float(present.mean())
    if plant is None and (np.isfinite(f).sum() < 12 and np.isfinite(y).sum() < 10):
        warnings.append("limited_observations")
    with np.load(ENCODER) as model:
        z = np.where(present, (values-model["mean"])/model["scale"], 0.)
        x = np.r_[np.clip(z, -6, 6), present]
        embedding = np.tanh(x @ model["w"] + model["b"])
    return Representation(embedding, views, coverage, tuple(warnings))
