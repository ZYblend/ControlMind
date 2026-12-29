# ControlMind

Choose a proportional gain for a continuous-time SISO plant and inspect the closed-loop results. The Python interface runs locally on a CPU. The package includes the weights needed for offline inference.

## Architecture · v0.2.0

With `policy="sequential"`, ControlMind uses the results of each closed-loop simulation to choose the next gain. The diagram follows one design run.

```mermaid
flowchart TD
    A["Plant, requirements and trial budget"] --> B{"Within model scope?"}
    B -->|No| C["Return outside_training_scope"]
    B -->|Yes| D["Initial model proposes a gain"]
    D --> E["Check closed-loop stability, phase margin<br/>and step-response overshoot"]
    E --> F["Record the trial and narrow the gain range"]
    F --> G{"Budget left and range wide enough?"}
    G -->|Yes| H["Use feedback to predict a gain adjustment"]
    H --> I["Keep the next gain within the search bounds"]
    I --> E
    G -->|No| J["Return all trials and the passing gain<br/>with the lowest steady-state error, if any"]
```

If no gain has passed and only one trial remains, the search tries the lower bound. If none passes, `result.best` is `None`. Use `ctrlai.assess()` to run the same checks on a single gain.

The default remains `grid`. [Compare all four policies](HOW_TO_USE.md#compare-search-policies) or read the [v0.2.0 release notes](CHANGELOG.md).

## How to use ControlMind

Install with Python 3.10 or newer and Git in a virtual environment.

```sh
python -m pip install --upgrade git+https://github.com/ZYblend/ControlMind.git@v0.2.0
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
