## Active experiment planning · v1.3.0

Compare competing models, choose an informative frequency and update model weights from measured complex responses. Planning runs offline and never commands hardware.

## Tracking diagnostics · v1.2.0

Inspect evidence for tracking peaks, narrowband error, offsets, limited excitation and actuator limits. Each finding includes alternative explanations and a follow-up check.

## Experimental data analysis · v1.1.0

Estimate frequency response from uniformly sampled input and output signals without a plant model. Select the signal path explicitly. Inspect excitation and coherence flags before interpreting results.

## Budgeted controller design · v1.0.0

Set a total simulation budget. ControlMind prioritizes families, checks candidate designs, and allocates remaining trials to promising families. Inspect the decision history and all rejected trials.

## Learned controller priorities · v0.9.0

Use a shared embedding and requirements to shortlist classical families and starting gain factors. Predictions are screening scores. Always check proposed controllers with the design engine.

## Shared system representations · v0.8.0

Encode model characteristics, complex frequency response or unit-step data into 128 values with explicit missing-data masks. Inspect coverage and warnings before using an embedding.

# ControlMind v0.7.0

Use one design interface for seven classical families plus full-state LQR and LQI. Compose reference feedforward, compare passing candidates and inspect tracking, control effort and disturbance response. Run a separate actuator-loop chirp on the selected design.

The experimental surrogate fits a local model during the search. Specialized P policies and existing call signatures remain available. State feedback requires a continuous SISO state-space model and access to its states.

# ControlMind v0.6.0

Call `ctrlai.recommend()` to rank P, PI, filtered PD, filtered PID, lead, lag and lead-lag controllers under common constraints. Choose a family directly with `ctrlai.tune()` or use `ctrlai.design()` for the specialized P policies.

# ControlMind v0.5.0

Tune filtered PID controllers and set your priorities with `ctrlai.Objectives`. Compare passing designs on tracking error, settling time, overshoot and high-frequency noise gain using `run.pareto`.

# ControlMind v0.4.0

Use `ctrlai.tune()` to search PI and filtered PD parameters. Inspect the returned controller, trial history and sampled settling time. Existing proportional searches remain available through `ctrlai.design()`.

# ControlMind v0.3.0

Choose `policy="rl"` for experimental proportional gain tuning with a fixed Q-table. Each trial's measured phase margin and overshoot guide the next gain adjustment. Grid search remains the default.

# ControlMind v0.2.0

- Choose `policy="sequential"` to adjust proportional gain using feedback from each trial.
- Choose `policy="bisection"` to compare midpoint refinement from the same initial prediction.
- Both policies use the same input limits as `mlp`. The package includes both models for offline CPU use.
- Existing calls retain the default grid search. The `mlp` policy and `assess()` interface remain available.

See the [usage guide](https://github.com/ZYblend/ControlMind/blob/v0.2.0/HOW_TO_USE.md) for examples and limitations.
