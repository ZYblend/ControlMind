"""Estimate L = Y/E from a reference chirp in simulated unity negative feedback."""
import control as ct
import numpy as np
import ctrlai
from ctrlai.chirp import sweep


if __name__ == "__main__":
    plant = ct.tf([10], [1, 7, 10, 2])
    design = ctrlai.tune(plant, "PI", budget=12).best
    if design is None:
        raise RuntimeError("No passing PI controller")
    wc = design.metrics.crossover_rad_s
    w, measured, model = sweep(plant * design.controller, wc / 5, 5 * wc)
    ratio = measured / model
    print(f"Model crossover {wc:.4f} rad/s, {len(w)} retained frequency bins")
    print(f"Maximum magnitude difference {max(abs(20*np.log10(abs(ratio)))):.5f} dB")
    print(f"Maximum phase difference {max(abs(np.angle(ratio, deg=True))):.5f} degrees")
