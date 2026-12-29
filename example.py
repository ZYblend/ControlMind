import control as ct
import ctrlai

plant = ct.tf([10], [1, 7, 10, 2])
targets = ctrlai.Requirements(min_phase_deg=50, max_overshoot=0.10)
for policy in ("grid", "mlp", "bisection", "sequential", "rl"):
    result = ctrlai.design(plant, targets, policy=policy, budget=5)
    print(policy, result.status, result.best)
    for trial in result.trials:
        print(f"  K={trial.gain:.3f}", trial.issues or "passed")
