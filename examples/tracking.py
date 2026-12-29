"""Compare unit-step responses for a mass with damping and a spring."""
import control as ct
import numpy as np

import ctrlai

plant = ct.ss([[0, 1], [-2, -1]], [[0], [1]], [[1, 0]], [[0]])
cases = {
    "Feedforward": ctrlai.tracking(plant, feedforward="dc"),
    "P": ctrlai.tracking(plant, 2),
    "P + FF": ctrlai.tracking(plant, 2, feedforward="dc"),
    "LQR + FF": ctrlai.tracking(plant, "LQR", Q=np.diag([4, 1]), R=1),
    "LQI": ctrlai.tracking(plant, "LQI", Q=np.diag([4, 1, 4]), R=1),
    "LQI + FF": ctrlai.tracking(plant, "LQI", Q=np.diag([4, 1, 4]), R=1, feedforward="dc"),
}
for label, design in cases.items():
    _, response = ct.step_response(design.system, np.linspace(0, 25, 5001), squeeze=True)
    y, u = response
    print(f"{label:14} final={design.output.dcgain():.3f} peak_y={y.max():.3f} peak_u={abs(u).max():.3f}")
