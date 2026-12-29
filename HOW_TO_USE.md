# How to use ControlMind

## Active experiment planning · v1.3.0

```python
import control as ct
import ctrlai
models = {"slow": ct.tf([1],[2,1]), "fast": ct.tf([1],[.5,1])}
grid = [.01, 1., 100.]  # rad/s
plan = ctrlai.plan_experiment(models, grid, noise=.05)
if plan.action == "measure":
    w = plan.omega
    measured = models["slow"](1j*w)  # synthetic observation
    updated = ctrlai.plan_experiment(models, grid, noise=.05, observations=[(w, measured)])
    print(w, updated.action, updated.weights)
```

Provide at least two continuous SISO models for the same measured path. Supply approved candidate frequencies, optional positive costs and prior weights. Each call uses the full observation history. The planner prefers large posterior variance of the complex response divided by noise variance and cost. It assumes independent Gaussian errors with the specified standard deviation per real and imaginary component. A high posterior weight only compares supplied hypotheses.

Pass a diagnose result as report to check Nyquist limits and hold on flagged actuator demand. The planner can stop at a posterior threshold, abstain when no useful frequencies remain, or request model review if all predictions miss an observation by over five noise scales. It does not choose safe excitation amplitudes, operate sensors or authorize a hardware test.

## Tracking diagnostics · v1.2.0

```python
import numpy as np
import ctrlai
r = np.random.default_rng(42).normal(size=4096)
report = ctrlai.diagnose(r, r + .2, 100)
for finding in report.findings:
    print(finding.code, finding.evidence, finding.check)
```

Use synchronous, equally spaced reference and output in the same units. Optional effort and actuator_limit must be supplied together. This deterministic screen flags tracking peaks with at least 3 dB local prominence, error tones with more than 15% of AC power in one bin, mean offsets over half the RMS error, and samples reaching 99% of a symmetric actuator limit. These heuristics can miss faults and cannot distinguish causes without more evidence. No flagged pattern is not a safety assessment.

## Experimental data analysis · v1.1.0

```python
import numpy as np
import ctrlai
x = np.random.default_rng(42).normal(size=4096)
data = ctrlai.analyze(x, .8*x, 100, excitation="broadband", path="plant")
omega, gain = data.reliable_pairs
print(len(omega), data.warnings)
```

Sampling frequency is in Hz. Optional band and returned omega use rad/s. For plant measurements supply actual plant input and output. For tracking use reference and output. The loop option assumes classical unity negative feedback without reference feedforward or additional paths. Closed-loop noise may bias estimates. Chirp mode requires a complete tapered sweep and decay tail. Its mask checks spectral excitation only. Broadband mode uses Welch averaging and a coherence threshold of 0.8. Never infer stability from a finite record. Pass a well-covered plant response to encode(frequency=data.reliable_pairs) only after checking for gaps.

## Budgeted controller design · v1.0.0

```python
import control as ct
import ctrlai
plant = ct.tf([1], [1, 3, 2])
plan = ctrlai.automatic(plant, budget=36)
print(plan.status, plan.evaluations, plan.history)
if plan.best:
    print(plan.best.kind, plan.best.metrics)
```

The budget covers candidate evaluations across the whole run. Small budgets can skip families. Specify kinds to restrict the comparison. A target_score stops at a batch boundary. The planner uses learned classical priorities when in scope and falls back to input order for explicit feedforward or unsupported inputs. State families follow the shortlisted classical families. It refines up to two passing families or distributes remaining trials among failed searches. No verified candidate does not imply infeasibility. See plan.recommendation.runs for the trial records. This is nominal simulation for engineering review only.

## Learned controller priorities · v0.9.0

```python
import control as ct
import ctrlai
plant = ct.tf([1], [1, 3, 2])
for suggestion in ctrlai.prioritize(plant)[:3]:
    print(suggestion.kind, suggestion.penalty, suggestion.gain_factor)
```

Lower predicted penalties indicate more promising frequency-response characteristics. Values can be negative and are neither probabilities nor proof of feasibility. Gain factors multiply the reciprocal plant DC gain. Predictions assume nominal classical feedback without a separate reference path. An empty tuple indicates abstention. Use `recommend` for broader simulation. State feedback still requires physical coordinates.

## Shared system representations · v0.8.0

```python
import control as ct
import ctrlai

plant = ct.tf([1], [1, 2, 1])
features = ctrlai.encode(plant)
print(features.views, features.coverage, features.embedding.shape)
```

Use view="structure", "response" or "hybrid" with models. For measurements pass frequency=(rad_per_s, complex_gain) or step=(seconds, unit_step_output), or both. Samples must be finite, ordered and in consistent units. Coverage is the fraction of populated input features. It is not confidence. The fixed grids cover 0.01–100 rad/s and 0.001–100 s. Interpolation between sparse samples can hide resonances. Training used stable zero-free plants of orders 1–4 with DC gains and pole magnitudes from 0.1 to 10. Treat other inputs as exploratory.

## Choose a controller and optimizer

The examples use `plant`, `model` and `targets` from the [README](README.md#design-and-inspect-a-controller). The design search supports stable minimum-phase strictly proper continuous SISO plants of order 1–4 with positive DC gain.

| Optimizer | Controller | How it chooses trials |
| --- | --- | --- |
| `auto` | All | Halton unless a state penalty R is given, then one Riccati solve |
| `halton` | All | Deterministic space-filling parameter samples |
| `surrogate` | All | Four initial samples, then a kernel model fitted to observed scores and constraint failures |
| `riccati` | LQR, LQI | One design using specified costs |
| `grid`, `mlp`, `bisection`, `sequential`, `rl` | P | Specialized gain proposals |

The surrogate is experimental. It learns only from the current run and saves no weights. Unsupported combinations raise an error. Pass `optimizers={"PI": "surrogate", "P": "grid"}` to customize a comparison containing those families. The older `tune(plant, kind, ...)` and explicit `design(plant, controller=kind, ...)` share the same engine. Use equal budgets when comparing them.

The result exposes `status`, `trials`, `pareto` and `best`. Each trial records the family, controller, metrics, score and feedback loop. Inspect `trial.metrics.issues` for failed checks. Unstable trials can lack a tracking model. Passing trials expose `response.output` and `response.effort` from reference to output and command, plus `disturbance` from additive plant-input disturbance to output. Plot these with `control.step_response`.

## Full-state feedback and feedforward

```python
import numpy as np

lqr = ctrlai.design(model, targets, controller="LQR", optimizer="riccati",
                    Q=np.diag([10., 4.]), R=0.2, feedforward="dc")
lqi = ctrlai.design(model, targets, controller="LQI", budget=12)
for result in (lqr, lqi):
    if result.best:
        print(result.best.response.K, result.best.response.Ki)
```

State feedback assumes measured states in the supplied coordinates. LQR uses u = −Kx + Fr. LQI adds −Ki z with z integrating reference minus output. The integrator is last in Q. Use positive semidefinite Q and positive scalar R. Sampled searches start from identity Q and unit R unless supplied, then vary diagonal state scaling and scalar effort weight. Each state candidate exposes Q and R. A stable design without measurable crossover fails the margin requirement. A scalar controller noise weight cannot represent multiple state sensors, so leave `noise_gain=0` for these comparisons.

Reference feedforward accepts a scalar, stable proper SISO filter or `"dc"` for nominal equilibrium compensation. LQR defaults to DC compensation. Other families default to zero. Explicit feedforward replaces the default. Use `ctrlai.tracking(plant, feedforward="dc")` for standalone feedforward or pass an existing feedback controller as the second argument. This standalone path checks internal stability without ranking. See [tracking examples](examples/tracking.py).

## Compatibility

Calls using only the original `design(plant, targets, policy=..., budget=...)` parameters still return a gain assessment and minimize step error. Use explicit `controller="P"` for weighted scoring and complete response models. Apply the combined response model whenever feedforward is present.

## Compare controller families

```python
choice = ctrlai.recommend(plant, targets, budget_per_kind=12)
for candidate in choice.ranked:
    print(candidate.kind, candidate.score, candidate.metrics)
if choice.best is not None:
    print(choice.best.controller)
```

For a transfer function the default comparison evaluates P, PI, PD, PID, LEAD, LAG and LEAD_LAG with the same number of trials per family. Twelve trials each means 84 checks. To narrow the comparison, pass `kinds=("PI", "PID")`. Set `objectives` as in the PID example below. Use `choice.runs["PI"].trials` to inspect all PI attempts, including failures. The ranking contains one passing design per successful family. If no design passes, `choice.best` is `None`.

Choose a family yourself with `ctrlai.tune(plant, "LEAD_LAG", targets)`. LEAD puts a zero below its pole and LAG reverses that order. LEAD_LAG cascades both stages. The reported gain is the scale factor. Use the complete transfer function for feedback. The P option here uses the same sampled search and weighted score as the other families. Use `ctrlai.design` for the dedicated P policies.

The recommendation compares simulated candidates under your weights. Unmodeled delays, saturation, noise spectra and implementation complexity can change the preferred design.

## Balance PID objectives

```python
weights = ctrlai.Objectives(error=1, settling=.05, overshoot=.2, noise_gain=.001)
pid = ctrlai.tune(plant, "PID", targets, objectives=weights, budget=24)
print(len(pid.pareto), "non-dominated candidates")
if pid.best:
    print(pid.best.controller, pid.best.score)
```

PID adds integral action and a filtered derivative. The search varies proportional gain, integral frequency and derivative frequency. The filter pole magnitude is ten times the derivative frequency. Phase margin and overshoot remain hard limits. For all tuned families, the weighted score combines absolute step error, settling seconds times the smallest plant pole magnitude, fractional overshoot and high-frequency controller gain times plant DC gain. The last term estimates noise amplification at high frequencies. It does not model a sensor spectrum.

Default weights are 1, 0.05, 0 and 0 respectively. Inspect `pareto` for passing trials where improving one of these four metrics would worsen another among the sampled candidates. The budget limits the search, so there is no global optimality guarantee.

## Tune PI and filtered PD

```python
for kind in ("PI", "PD"):
    run = ctrlai.tune(plant, kind, targets, budget=12)
    print(kind, run.seed_source)
    if run.best is not None:
        print(run.best.controller, run.best.metrics)
        closed = ct.feedback(plant * run.best.controller)
```

Use the returned controller transfer function when closing the loop. The gain field alone contains only the proportional coefficient. PI adds an integrator and PD applies a first-order derivative filter. The search samples proportional gain and a frequency parameter using a deterministic Halton sequence. The starting scale comes from the P model or, outside its scope, twice the reciprocal plant DC gain.

Each passing design gets a score of absolute unit-step error plus 0.05 times settling time in seconds times the smallest plant pole magnitude. Settling uses a sampled 2% band around the final value. Lower scores win. If no candidate passes, inspect `run.trials` before increasing the budget.

## Try reinforcement learning for P control

```python
rl = ctrlai.design(plant, targets, policy="rl", budget=5)
print(rl.status, rl.best)
```

This offline policy tries distinct gains on a 25-level grid within the same bounds and plant scope as the MLP. It may stop early if it runs out of moves or reaches a passing maximum gain. Compare the result with sequential search before choosing a gain. The policy never updates itself on your system.

## Check an existing gain

```python
assessment = ctrlai.assess(plant, gain=2.0, requirements=targets)
print(assessment.phase_deg, assessment.crossover_rad_s)
print(assessment.overshoot, assessment.step_error)
print(assessment.issues)
```

A gain of 2 violates both the phase-margin and overshoot limits in this example. Phase is in degrees and crossover frequency is in radians per second. Overshoot and absolute unit-step error are fractions. A missing value means the check could not produce that metric.

## Compare search policies

```python
for policy in ("grid", "mlp", "bisection", "sequential"):
    run = ctrlai.design(plant, targets, policy=policy, budget=5)
    print(policy, run.status, run.best)
    for trial in run.trials:
        print(trial.gain, trial.issues or "passed")
```

The dedicated P policies require a stable, minimum-phase, strictly proper continuous SISO transfer function of order 1–4 with positive DC gain. The budget limits the number of gains evaluated.

- **grid** is the default. It samples DC loop gains geometrically from 1.01 to 100.
- **mlp** uses the included model to suggest a gain and checks nearby values within the same bounds.
- **bisection** starts from the same prediction and tests the geometric midpoint of the remaining gain range after each check.
- **sequential** starts from that prediction and uses a second model to adjust the gain based on the latest measurements and failed checks.

The model-based P policies share the same input limits. Use real poles with a fastest-to-slowest rate ratio up to 100, no zeros, a phase target of 35–75° and an overshoot limit of 0.05–0.30.

Both adaptive policies narrow the range after each trial. If the last trial arrives without a passing gain, they check the lower bound. They can stop early when the range becomes narrow.

In the README example, `sequential` starts near 0.679. The next gain of 0.752 exceeds the overshoot limit, so the search steps back to 0.710. After five trials it selects approximately 0.713.

## Interpret the result

| Status | What to do |
| --- | --- |
| `accepted` | Inspect `best`. Unified calls use weighted scores. Legacy P calls minimize step error. |
| `outside_training_scope` | The learned policy abstained. Try `policy="grid"` for a supported plant. |
| `no_verified_candidate` | Inspect `trials` and consider more evaluations. The search cannot establish infeasibility. |

A passing candidate needs stable closed-loop poles, measurable crossover, adequate phase margin and acceptable overshoot. The harness uses the lowest signed phase margin across detected crossovers. An unresolved step response or missing crossover prevents acceptance. Check that `best` exists before using its gain.

## Check loop gain with a chirp

From the repository root on the main branch, run the [standalone example](examples/chirp_loop.py) with ControlMind v0.7.0 installed.

```sh
python -m examples.chirp_loop
```

The example injects a logarithmic chirp at the reference of a stable unity negative-feedback simulation. With tracking error E = R − Y, estimate loop gain as Y/E at each retained FFT frequency. Using Y/R instead would give the closed-loop response. The example uses a tapered sweep, waits for transients to decay and excludes bins with weak error excitation.

For a unified candidate, use `candidate.chirp(low, high)`. This isolates the actuator return ratio with the reference path disconnected, including for state feedback. Never interpret Y/E from a combined reference-feedforward simulation as loop gain.

For a classical feedback loop alone, call `ctrlai.sweep(plant * controller, low, high)` with band limits in rad/s. It returns angular frequency, the complex estimate and the analytical loop response. For a scalar P gain use `plant * gain`.

This optional comparison checks numerical consistency on the same model. It cannot establish robustness or validate hardware. Design acceptance continues to use analytical margins and a separate step simulation.
