"""Compare feedback designs, then check the selected actuator return ratio."""
import control as ct
import numpy as np
import ctrlai

plant = ct.ss([[0, 1], [-2, -1]], [[0], [1]], [[1, 0]], [[0]])
choice = ctrlai.recommend(plant, budget_per_kind=6, feedforward="dc")
for name, run in choice.runs.items():
    print(name, run.status, run.best and round(run.best.score, 4))
if choice.best:
    best = choice.best
    wc = best.metrics.crossover_rad_s
    w, measured, nominal = best.chirp(wc / 4, 4 * wc)
    _, effort = ct.step_response(best.response.effort)
    print("Selected", best.kind, "peak command", float(np.max(abs(effort))))
    print("Peak loop difference (dB)", max(abs(20 * np.log10(abs(measured / nominal)))))
