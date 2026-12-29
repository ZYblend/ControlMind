"""Feedback-guided search for stable real-pole, zero-free plants."""
from pathlib import Path

import numpy as np

from .harness import assess
from .policy import features, propose

WEIGHTS = Path(__file__).with_name("sequential.npz")
LOW, HIGH = np.log([1.01, 100.])


def observation(base, trial, req, position):
    """Signed slack, availability flags and the current log DC loop gain."""
    phase = trial.phase_deg
    peak = trial.overshoot
    return np.r_[base, position / HIGH, float(not trial.issues),
                 phase is not None, 0 if phase is None else (phase - req.min_phase_deg) / 90,
                 peak is not None, 0 if peak is None else min(peak - req.max_overshoot, 1.) * 3]


def correction(x, weights):
    h = np.tanh(x @ weights["w"] + weights["b"])
    return (h @ weights["v"] + weights["c"]).item()


def search(plant, req, budget, learned, evaluate=None):
    base = features(plant, req)
    if base is None:
        return None
    dc = float(plant.dcgain())
    pos = float(np.clip(np.log(propose(plant, req) * dc), LOW, HIGH))
    if learned:
        with np.load(WEIGHTS, allow_pickle=False) as archive:
            weights = dict(archive)
    lo, hi = LOW, HIGH
    trials = []
    passed = False
    for _ in range(budget):
        trial = (evaluate or assess)(plant, float(np.exp(pos) / dc), req)
        trials.append(trial)
        # On this family use pass/fail as a heuristic bracket, never a proof.
        if trial.issues:
            hi = pos
        else:
            passed = True
            lo = pos
        width = hi - lo
        if width < 1e-5 or len(trials) == budget:
            break
        if not passed and len(trials) == budget - 1:
            pos = LOW
        elif learned:
            delta = correction(observation(base, trial, req, pos), weights)
            pos = float(np.clip(pos + delta, lo + .03 * width, hi - .03 * width))
        else:
            pos = (lo + hi) / 2
    return tuple(trials)
