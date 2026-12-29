"""Specialized scalar proposals with a common evaluation callback."""
import numpy as np

from .policy import propose
from .sequential import search
from .rl import search_rl

P_ONLY = ("grid", "mlp", "rl", "sequential", "bisection")


def proportional(plant, req, budget, name, evaluate=None):
    from .harness import assess
    if name == "rl":
        return search_rl(plant, req, budget, evaluate)
    if name in ("sequential", "bisection"):
        return search(plant, req, budget, name == "sequential", evaluate)
    dc = float(plant.dcgain())
    if name == "grid":
        gains = np.geomspace(1.01, 100, budget) / dc
    else:
        seed = propose(plant, req)
        if seed is None:
            return None
        offsets = [0] + [(-1)**i * ((i+1)//2) for i in range(1, budget)]
        gains = np.clip(seed * 1.15**np.array(offsets), 1.01/dc, 100/dc)
    return tuple((evaluate or assess)(plant, k, req) for k in dict.fromkeys(map(float, gains)))


def proposals(dimensions, budget, method, trials):
    """Fit a local kernel surrogate to this run's completed trials only."""
    from scipy.stats import qmc
    from scipy.spatial.distance import cdist

    sampler = qmc.Halton(dimensions, scramble=False)
    pool = sampler.random(budget if method != "surrogate" else max(64, budget * 4))
    pool[0] = .5
    if method != "surrogate":
        yield from pool
        return
    if dimensions == 1:
        pool[1] = 0.0  # first Halton coordinate would repeat the center
    used = []
    for i in range(budget):
        pick = 0
        if i >= 4:
            # Feasible costs in [0,1), violations in [1,2]. Favor unexplored regions.
            costs = []
            for trial in trials:
                m = trial.metrics
                if not m.issues:
                    costs.append(trial.score / (1 + trial.score))
                else:
                    costs.append(2. if m.overshoot is None else 1. + min(1., .25 * len(m.issues)))
            x = np.asarray(used[-64:])
            kernel = np.exp(-cdist(x, x, "sqeuclidean") * 6)
            cross = np.exp(-cdist(x, pool, "sqeuclidean") * 6)
            coefficients = np.linalg.solve(kernel + .001 * np.eye(len(x)), cross)
            mean = 1 + (np.asarray(costs[-64:]) - 1) @ coefficients
            spread = np.sqrt(np.maximum(0., 1 - (cross * coefficients).sum(axis=0)))
            pick = int(np.argmin(mean - .5 * spread))
        used.append(pool[pick])
        pool = np.delete(pool, pick, axis=0)
        yield used[-1]
