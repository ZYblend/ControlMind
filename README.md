# ControlMind

Design a controller, analyze measured signals or plan the next frequency measurement for a continuous-time SISO system. The Python interface runs locally on a CPU. The package includes the weights needed for offline inference.

## Architecture · v1.3.0

Compare competing models, choose an informative frequency and update model weights from measured complex responses. Planning runs offline and never commands hardware.

```mermaid
flowchart TD
    A["Model or measured data"] --> B["encode · masked system representation"]
    B --> C["prioritize · classical controller suggestions"]
    C -->|With a plant model| D["automatic · design, verify and refine"]
    A --> E["analyze · frequency response and quality"]
    E --> F["diagnose · tracking evidence and hypotheses"]
    F -->|Optional report| G["plan_experiment · compare supplied models"]
    H["Candidate models, costs and noise"] --> G
    G --> I{"Decision"}
    I -->|Measure| J["Review and obtain a complex response"]
    J -->|Update observations| G
    I -->|Stop or abstain| K["Review evidence and model assumptions"]
```

[Examples and limits](HOW_TO_USE.md) · [Release history](CHANGELOG.md)

## Controller design engine

Choose the controller independently of the optimizer. The same evaluator checks every design. The recommendation API runs that process across families and compares the passing results.

```mermaid
flowchart TD
    A["Plant, targets and priorities"] --> B["design or tune · one family"]
    A --> C["recommend · compare families"]
    C --> B
    B --> D["Feedback · P, PI, PD, PID, lead, lag, lead-lag, LQR or LQI"]
    D --> E["Optimizer · Halton, surrogate, Riccati or specialized P policy"]
    E --> F["Build feedback and optional reference feedforward"]
    F --> G["Check internal stability"]
    G --> H["Analytical return ratio · crossover and phase margin"]
    G --> I["Combined step response · tracking and settling"]
    H --> J["Shared trial metrics and constraint checks"]
    I --> J
    J -->|Adaptive search| E
    J --> K["Score passing trials and rank designs"]
    K -.-> L["Optional chirp · verify actuator loop with reference path off"]
```

The optimizer proposes parameters. The feedback loop determines stability margins. Reference feedforward changes tracking and actuator effort, so inspect the complete response before selecting a design.

## How to use ControlMind

Install with Python 3.10 or newer and Git in a virtual environment.

```sh
python -m pip install --upgrade git+https://github.com/ZYblend/ControlMind.git@v1.3.0
```

## Design and inspect a controller

```python
import control as ct
import ctrlai

plant = ct.tf([10], [1, 7, 10, 2])
targets = ctrlai.Requirements(min_phase_deg=50, max_overshoot=0.10)
run = ctrlai.design(plant, targets, controller="PI", optimizer="surrogate", budget=12)
print(run.status)
if run.best is not None:
    print(run.best.metrics)
    time, output = ct.step_response(run.best.response.output)
```

## Compare feedback families with feedforward

```python
model = ct.ss([[0, 1], [-2, -1]], [[0], [1]], [[1, 0]], [[0]])
choice = ctrlai.recommend(model, targets, feedforward="dc", budget_per_kind=6)
for candidate in choice.ranked:
    print(candidate.kind, candidate.score)
if choice.best is not None:
    best = choice.best
    wc = best.metrics.crossover_rad_s
    frequency, estimated, analytical = best.chirp(wc / 4, 4 * wc)
    time, command = ct.step_response(best.response.effort)
```

The default comparison includes nine families for an explicit state-space model and seven for a transfer function. Only passing candidates appear in the ranking. Lower scores are better. See the [usage guide](HOW_TO_USE.md), [working example](examples/unified.py) and [release notes](CHANGELOG.md).

## Tune proportional gain

Set a minimum phase margin of 50° and allow 10% overshoot. Ask ControlMind to evaluate up to five gains.

```python
import control as ct
import ctrlai

plant = ct.tf([10], [1, 7, 10, 2])
targets = ctrlai.Requirements(min_phase_deg=50, max_overshoot=0.10)
result = ctrlai.design(plant, targets, policy="sequential", budget=5)

print(result.status)
if result.best is not None:
    print(result.best)
    closed_loop = ct.feedback(result.best.gain * plant)
    time, output = ct.step_response(closed_loop)
```

For this plant, expect a gain near **0.713**, phase margin around **75.9°** and overshoot near **9.8%**. The unit-step tracking error remains about **21.9%**. Overshoot is measured relative to the final output, so satisfying the overshoot limit can still leave a tracking error.

See [How to use](HOW_TO_USE.md) to evaluate an existing gain, compare policies and interpret failures. The [runnable example](example.py) prints every trial.

## Scope

Design search assumes stable minimum-phase strictly proper continuous SISO models of order 1–4 with positive DC gain. State feedback requires access to all states. It checks the nominal model with numerical calculations and sampled simulation. Sampling can miss peaks and slow modes. Validate independently before using any gain on hardware.

[Apache License 2.0](LICENSE)
