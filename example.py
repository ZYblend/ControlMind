import control as ct
import ctrlai

plant = ct.tf([10], [1, 7, 10, 2])
targets = ctrlai.Requirements(min_phase_deg=50, max_overshoot=0.10)
for policy in ("grid", "mlp", "bisection", "sequential", "rl"):
    result = ctrlai.design(plant, targets, policy=policy, budget=5)
    print(policy, result.status, result.best)
    for trial in result.trials:
        print(f"  K={trial.gain:.3f}", trial.issues or "passed")
for kind in ("PI", "PD"):
    run = ctrlai.tune(plant, kind, targets, budget=12)
    print(kind, run.seed_source)
    if run.best is not None:
        print(run.best.controller, run.best.metrics)
        closed = ct.feedback(plant * run.best.controller)
weights = ctrlai.Objectives(error=1, settling=.05, overshoot=.2, noise_gain=.001)
pid = ctrlai.tune(plant, "PID", targets, objectives=weights, budget=24)
print(len(pid.pareto), "non-dominated candidates")
if pid.best:
    print(pid.best.controller, pid.best.score)
choice = ctrlai.recommend(plant, targets, budget_per_kind=12)
for candidate in choice.ranked:
    print(candidate.kind, candidate.score, candidate.metrics)
if choice.best is not None:
    print(choice.best.controller)
