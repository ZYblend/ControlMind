"""Offline, finite-hypothesis design of frequency-response experiments."""
from dataclasses import dataclass

import numpy as np
from scipy.special import softmax


@dataclass(frozen=True)
class Experiment:
    action: str
    omega: float | None
    weights: dict[str, float]
    utility: float
    reason: str


def plan_experiment(models, frequencies, *, noise, observations=(), prior=None,
                    costs=None, report=None, threshold=.95):
    """Select a frequency using posterior complex-response variance per noise and cost.

    Frequencies are rad/s. Measurements must describe the same path as the models.
    Noise is the standard deviation of each independent real/imaginary component.
    """
    names = tuple(models)
    w = np.asarray(frequencies,float)
    if len(names)<2 or w.ndim!=1 or not len(w) or not np.all(np.isfinite(w) & (w>0)):
        raise ValueError("Supply two or more models and positive finite frequencies")
    if not np.isfinite(noise) or noise<=0 or not .5<threshold<=1:
        raise ValueError("Expected positive noise and a threshold in (0.5,1]")
    cost = np.ones_like(w) if costs is None else np.asarray(costs,float)
    if cost.shape!=w.shape or not np.all(np.isfinite(cost) & (cost>0)):
        raise ValueError("Use a positive cost per frequency")
    if prior is not None and set(prior)!=set(names):
        raise ValueError("Supply one prior weight per hypothesis")
    probs = np.array([prior[n] if prior is not None else 1 for n in names],float)
    if not np.all(np.isfinite(probs) & (probs>0)):
        raise ValueError("Prior weights must be finite and positive")
    for model in models.values():
        if not model.issiso() or model.dt!=0:
            raise ValueError("Expected continuous SISO transfer functions")

    def predict(omega):
        values = np.array([complex(model(1j*omega)) for model in models.values()])
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model response")
        return values

    def result(action, reason, omega=None, utility=0.):
        return Experiment(action, omega, dict(zip(names,softmax(logp).tolist())),utility,reason)

    logp = np.log(probs)
    if report is not None and any(f.code=="actuator_limit" for f in report.findings):
        return result("hold","Review actuator headroom before considering further excitation.")
    seen = set()
    for freq, response in observations:
        if not np.isfinite(freq) or freq<=0 or not np.isfinite(response):
            raise ValueError("Expected positive frequency and finite complex measurement")
        distance = abs(predict(freq)-response)/noise
        if np.min(distance)>5:
            return result("review_models","All hypotheses disagree with a measurement by over five noise scales.")
        logp -= .5 * distance**2
        seen.add(freq)
    posterior = softmax(logp)
    if posterior.max()>=threshold:
        return result("stop","A hypothesis reached the requested posterior threshold.")
    if report is not None:
        if np.any(w>=np.pi*report.spectrum.sampling_frequency):
            raise ValueError("Candidate frequency reaches the record Nyquist limit")
    choices = []
    for freq,price in zip(w,cost):
        if freq in seen:
            continue
        pred = predict(freq)
        variance = posterior @ abs(pred - posterior @ pred)**2
        choices.append((float(variance/(noise**2*price)),float(freq)))
    if not choices or max(choices)[0]<1e-6:
        return result("abstain","No informative unmeasured frequency in the supplied set.")
    utility,omega = max(choices)
    return result("measure","Largest weighted model disagreement per noise variance and cost.",
                  omega,utility)
