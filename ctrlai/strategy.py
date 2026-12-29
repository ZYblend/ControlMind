"""Prioritize controller proposals. Scores are relative frequency-domain proxies."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .harness import Requirements
from .representation import encode, Representation
from .tuning import FAMILIES


@dataclass(frozen=True)
class Strategy:
    kind: str
    penalty: float
    gain_factor: float


def prioritize(plant, requirements=Requirements(), *, kinds=FAMILIES):
    """Return unverified screening proposals for nominal classical feedback."""
    kinds = tuple(kinds)
    if not kinds or not set(kinds).issubset(FAMILIES):
        raise ValueError("Choose classical feedback families")
    z = plant if isinstance(plant, Representation) else encode(plant)
    if z.warnings or not 35 <= requirements.min_phase_deg <= 75 or not .05 <= requirements.max_overshoot <= .30:
        return ()
    x = np.r_[z.embedding, requirements.min_phase_deg/60, requirements.max_overshoot*5]
    with np.load(Path(__file__).with_name("strategy.npz")) as m:
        costs = (np.tanh(x @ m["w"] + m["b"]) @ m["v"] + m["c"]).reshape(len(FAMILIES),5)
    proposals = [Strategy(name, float(row.min()), (1.1,2.,4.,8.,16.)[row.argmin()])
                 for name,row in zip(FAMILIES,costs) if name in kinds]
    return tuple(sorted(proposals,key=lambda p:p.penalty))
