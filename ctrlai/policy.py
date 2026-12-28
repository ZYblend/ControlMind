"""Small NumPy policy trained on real all-pole plants."""
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("policy.npz")


def features(plant, req):
    poles = plant.poles()
    if len(plant.zeros()) or np.any(abs(poles.imag) > 1e-6 * abs(poles.real)):
        return None
    rates = np.sort(-poles.real)
    ratios = rates / rates[0]
    if (ratios[-1] > 100 or not 35 <= req.min_phase_deg <= 75
            or not .05 <= req.max_overshoot <= .30):
        return None
    return np.r_[np.pad(np.log10(ratios), (0, 4-len(rates)), constant_values=-1),
                 req.min_phase_deg / 60, req.max_overshoot * 5]


def propose(plant, req):
    x = features(plant, req)
    if x is None:
        return None
    with np.load(WEIGHTS, allow_pickle=False) as model:
        h = np.tanh(x @ model["w"] + model["b"])
        return float(np.exp((h @ model["v"] + model["c"]).item()) / plant.dcgain())
