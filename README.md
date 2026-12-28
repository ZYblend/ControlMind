# ControlMind

Choose a proportional gain for a continuous-time SISO plant and inspect the closed-loop results. The Python interface runs locally on a CPU. The package includes the weights needed for offline inference.

## How to use ControlMind

Install with Python 3.10 or newer and Git in a virtual environment.

```sh
python -m pip install git+https://github.com/ZYblend/ControlMind.git
```

Set a minimum phase margin of 50° and allow 10% overshoot. Ask ControlMind to evaluate up to five gains.

```python
import control as ct
import ctrlai

plant = ct.tf([10], [1, 7, 10, 2])
targets = ctrlai.Requirements(min_phase_deg=50, max_overshoot=0.10)
result = ctrlai.design(plant, targets, policy="mlp", budget=5)

print(result.status)
if result.best is not None:
    print(result.best)
    closed_loop = ct.feedback(result.best.gain * plant)
    time, output = ct.step_response(closed_loop)
```

For this plant, expect a gain near **0.679**, phase margin around **78°** and overshoot near **8.9%**. The unit-step tracking error remains about **22.7%**. Overshoot is measured relative to the final output, so satisfying the overshoot limit can still leave a tracking error.

See [How to use](HOW_TO_USE.md) to evaluate an existing gain, compare policies and interpret failures. The [runnable example](example.py) prints every trial.

## Scope

ControlMind assumes unity negative feedback and positive proportional gain. It checks the nominal model with numerical calculations and sampled simulation. Sampling can miss peaks and slow modes. Validate independently before using any gain on hardware.

[Apache License 2.0](LICENSE)
