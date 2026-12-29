# ControlMind

Tune a controller for a continuous-time SISO plant and inspect the closed-loop results. The Python interface runs locally on a CPU. The package includes the weights needed for offline inference.

## Architecture · v0.6.0

Call `ctrlai.recommend()` to rank P, PI, filtered PD, filtered PID, lead, lag and lead-lag controllers under common constraints. Choose a family directly with `ctrlai.tune()` or use `ctrlai.design()` for the specialized P policies.

```mermaid
flowchart TD
A["Plant, requirements and priorities"] --> B{"Design task"}
    B -->|Compare families| C["recommend · equal budget per family"]
    B -->|Choose one| D["tune · sample controller parameters"]
    C --> D
    B -->|P policies| E["design · grid, MLP, adaptive or RL"]
    D --> F["Closed-loop checks and step simulation"]
    E --> F
    F --> G["Compare passing designs"]
    G --> H["Family ranking or best candidate and trials"]
```

[Usage guide](HOW_TO_USE.md) · [Release notes](CHANGELOG.md)

## How to use ControlMind

Install with Python 3.10 or newer and Git in a virtual environment.

```sh
python -m pip install --upgrade git+https://github.com/ZYblend/ControlMind.git@v0.6.0
```

## Compare controller families

```python
import control as ct
import ctrlai

plant = ct.tf([10], [1, 7, 10, 2])
result = ctrlai.recommend(plant, budget_per_kind=12)
for design in result.ranked:
    print(design.kind, design.score)
if result.best is not None:
    print(result.best.controller)
```

The default limits are 50° minimum phase margin and 10% maximum overshoot. Each family gets 12 trials in this example. Lower scores are better. Only passing families appear in the ranking.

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

ControlMind assumes unity negative feedback and positive controller gains. It checks the nominal model with numerical calculations and sampled simulation. Sampling can miss peaks and slow modes. Validate independently before using any gain on hardware.

[Apache License 2.0](LICENSE)
