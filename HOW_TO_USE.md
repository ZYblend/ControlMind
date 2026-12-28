# How to use ControlMind

Start with the [installation and design example](README.md#how-to-use-controlmind). The following snippets reuse its plant and targets.

## Check an existing gain

```python
assessment = ctrlai.assess(plant, gain=2.0, requirements=targets)
print(assessment.phase_deg, assessment.crossover_rad_s)
print(assessment.overshoot, assessment.step_error)
print(assessment.issues)
```

A gain of 2 violates both the phase-margin and overshoot limits in this example. Phase is in degrees and crossover frequency is in radians per second. Overshoot and absolute unit-step error are fractions. A missing value means the check could not produce that metric.

## Compare the two searches

```python
for policy in ("grid", "mlp"):
    run = ctrlai.design(plant, targets, policy=policy, budget=5)
    print(policy, run.status, run.best)
    for trial in run.trials:
        print(trial.gain, trial.issues or "passed")
```

Both searches require a stable, minimum-phase, strictly proper continuous SISO transfer function of order 1–4 with positive DC gain. The budget limits the number of gains evaluated.

- **grid** is the default. It samples DC loop gains geometrically from 1.01 to 100.
- **mlp** uses the included model to suggest a gain and checks nearby values within the same bounds. Use real poles with a fastest-to-slowest rate ratio up to 100, no zeros, a phase target of 35–75° and an overshoot limit of 0.05–0.30.

## Interpret the result

| Status | What to do |
| --- | --- |
| `accepted` | Inspect `best`. It has the smallest unit-step error among passing trials. |
| `outside_training_scope` | The learned policy abstained. Try `policy="grid"` for a supported plant. |
| `no_verified_candidate` | Inspect `trials` and consider more evaluations. The search cannot establish infeasibility. |

A passing candidate needs stable closed-loop poles, measurable crossover, adequate phase margin and acceptable overshoot. The harness uses the lowest signed phase margin across detected crossovers. An unresolved step response or missing crossover prevents acceptance. Check that `best` exists before using its gain.
