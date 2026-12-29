# ControlMind

Choose a proportional gain for a continuous-time SISO plant and inspect the closed-loop results. The Python interface runs locally on a CPU. The package includes the weights needed for offline inference.

## Architecture · v0.3.0

Choose `policy="rl"` for experimental proportional gain tuning with a fixed Q-table. Each trial's measured phase margin and overshoot guide the next gain adjustment. Grid search remains the default.

```mermaid
flowchart TD
A["Plant and limits"] --> B["Start at DC loop gain level 8 of 0–24"]
    B --> C["Check stability, phase margin and step response"]
    C --> D{"Another trial available?"}
    D -->|Yes| E["Q-table chooses an untried gain step"]
    E --> C
    D -->|No| F["Return trials and best passing gain if available"]
```

[Usage guide](HOW_TO_USE.md) · [Release notes](CHANGELOG.md)

## How to use ControlMind

Install with Python 3.10 or newer and Git in a virtual environment.

```sh
python -m pip install --upgrade git+https://github.com/ZYblend/ControlMind.git@v0.3.0
```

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

ControlMind assumes unity negative feedback and positive proportional gain. It checks the nominal model with numerical calculations and sampled simulation. Sampling can miss peaks and slow modes. Validate independently before using any gain on hardware.

[Apache License 2.0](LICENSE)
