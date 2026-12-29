# ControlMind

Tune a controller for a continuous-time SISO plant and inspect the closed-loop results. The Python interface runs locally on a CPU. The package includes the weights needed for offline inference.

## Architecture · v0.4.0

Use `ctrlai.tune()` to search PI and filtered PD parameters. Inspect the returned controller, trial history and sampled settling time. Existing proportional searches remain available through `ctrlai.design()`.

```mermaid
flowchart TD
A["Plant and requirements"] --> B["Choose PI or filtered PD"]
    B --> C["Set gain scale from P model or DC gain"]
    C --> D["Sample gain and frequency pairs"]
    D --> E["Check stability, phase margin and overshoot"]
    E --> F["Rank passing designs by tracking error and settling time"]
    F --> G["Return controller and trial history"]
```

[Usage guide](HOW_TO_USE.md) · [Release notes](CHANGELOG.md)

## How to use ControlMind

Install with Python 3.10 or newer and Git in a virtual environment.

```sh
python -m pip install --upgrade git+https://github.com/ZYblend/ControlMind.git@v0.4.0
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

ControlMind assumes unity negative feedback and positive controller gains. It checks the nominal model with numerical calculations and sampled simulation. Sampling can miss peaks and slow modes. Validate independently before using any gain on hardware.

[Apache License 2.0](LICENSE)
