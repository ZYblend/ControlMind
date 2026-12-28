# ControlMind

Choose a proportional gain for a continuous-time SISO plant and inspect the closed-loop results. The Python interface runs locally on a CPU. The package includes the weights needed for offline inference.

## Architecture · v0.1.0

Use `ctrlai.design()` to search for a proportional gain or `ctrlai.assess()` to check one you already have. Both use the same deterministic checks.

```mermaid
flowchart TD
    A["Plant model and design requirements"] --> B["ctrlai.design()"]
    A --> C["ctrlai.assess() with your gain"]
    B -->|grid · default| D["Sample gains on a logarithmic grid"]
    B -->|mlp| E["Neural network suggests a starting gain"]
    E --> F["Try the starting gain and nearby values"]
    D --> G["Check each gain for closed-loop stability,<br/>phase margin and step-response overshoot"]
    F --> G
    C --> G
    G -->|design| H["Return all trials and the passing gain<br/>with the lowest steady-state error"]
    G -->|assess| I["Return metrics and failed checks"]
```

The neural network only suggests where to start. The search evaluates up to `budget` gains. If none passes, `result.best` is `None`. The MLP also returns no gain when the problem falls outside its [supported range](HOW_TO_USE.md#compare-the-two-searches).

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
