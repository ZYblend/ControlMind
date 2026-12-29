"""Tabular gain policy on a finite log-spaced DC loop gain grid."""
from pathlib import Path

import numpy as np

from .harness import assess
from .policy import features

LEVELS = np.geomspace(1.01, 100, 25)
MOVES = np.array([-8, -4, -2, -1, 1, 2, 4, 8])
TABLE = Path(__file__).with_name("q.npy")


def state(index, trial, req):
    if trial.phase_deg is None or trial.overshoot is None:
        return index, 0
    slack = min((trial.phase_deg - req.min_phase_deg) / 90,
                req.max_overshoot - trial.overshoot)
    return index, 1 + int(np.searchsorted([-.15, -.04, 0, .04, .12], slack, side="right"))


def actions(index, visited):
    return [a for a, delta in enumerate(MOVES)
            if 0 <= index + delta < len(LEVELS) and index + delta not in visited]


def search_rl(plant, req, budget, evaluate=None):
    if features(plant, req) is None:
        return None
    q = np.load(TABLE, allow_pickle=False)
    index = 8
    seen, trials = set(), []
    for _ in range(budget):
        trial = (evaluate or assess)(plant, float(LEVELS[index] / plant.dcgain()), req)
        trials.append(trial)
        seen.add(index)
        options = actions(index, seen)
        if not options or (index == len(LEVELS)-1 and not trial.issues):
            break
        scores = q[state(index, trial, req)]
        index += MOVES[max(options, key=scores.__getitem__)]
    return tuple(trials)
