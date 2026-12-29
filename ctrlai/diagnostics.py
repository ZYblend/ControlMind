"""Evidence-based screening. Findings are hypotheses, never causal identifications."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks, periodogram

from .measurements import analyze, records, Spectrum


@dataclass(frozen=True)
class Finding:
    code: str
    evidence: str
    possible_causes: tuple[str, ...]
    check: str
    omega: float | None = None


@dataclass(frozen=True)
class Diagnosis:
    spectrum: Spectrum
    findings: tuple[Finding, ...]
    status: str
    rms_error: float


def diagnose(reference, output, sampling_frequency, *, excitation="broadband",
             band=None, effort=None, actuator_limit=None):
    """Screen tracking records in common units and optionally check actuator headroom."""
    r,y = records(reference,output,sampling_frequency)
    data = analyze(r,y,sampling_frequency,excitation=excitation,band=band)
    error = r-y
    rms = float(np.sqrt(np.mean(error**2)))
    findings = []
    if (effort is None) != (actuator_limit is None):
        raise ValueError("Provide both effort and a symmetric actuator limit")
    if effort is not None:
        _,u = records(r,effort,sampling_frequency)
        if not np.isfinite(actuator_limit) or actuator_limit<=0:
            raise ValueError("Expected positive actuator limit")
        fraction = np.mean(abs(u)>=.99*actuator_limit)
        if fraction>0:
            findings.append(Finding("actuator_limit", f"{fraction:.1%} of samples near or above limit",
                                    ("saturation","command clipping","incorrect scaling"),
                                    "Inspect demand and measured actuator output before excitation."))
    if data.reliable.mean()<.8 or data.reliable.sum()<8:
        findings.append(Finding("limited_evidence",f"{data.reliable.sum()}/{len(data.omega)} bins usable",
                                ("poor excitation","measurement noise","nonstationarity"),
                                "Repeat under matched conditions and check synchronization."))
    # Do not interpolate through unreliable bins when finding resonances.
    indices = np.flatnonzero(data.reliable)
    peaks = []
    for group in np.split(indices,np.flatnonzero(np.diff(indices)>1)+1):
        if len(group)<5:
            continue
        db = 20*np.log10(np.maximum(abs(data.response[group]),1e-12))
        loc,info = find_peaks(db,prominence=3)
        peaks.extend(zip(info["prominences"],group[loc]))
    if peaks:
        prominence,i = max(peaks)
        findings.append(Finding("tracking_peak", f"{prominence:.2f} dB local prominence",
                                ("closed-loop resonance","reference filtering","flexible mode"),
                                "Compare the tracking response with a separate return-ratio measurement.",
                                float(data.omega[i])))
    freq,power = periodogram(error,fs=sampling_frequency,window="hann")
    i = int(np.argmax(power[1:]))+1
    if rms > 1e-9 and power[i]>.15*power.sum() and i>=3:
        findings.append(Finding("error_tone",f"{power[i]/power.sum():.1%} of AC error power in one bin",
                                ("periodic reference","disturbance","oscillation"),
                                "Check whether the frequency follows the command or operating speed.",
                                float(2*np.pi*freq[i])))
    if rms>1e-9 and abs(error.mean())>.5*rms:
        findings.append(Finding("persistent_offset",f"Mean tracking error {error.mean():.4g}",
                                ("sensor bias","finite DC gain","unsettled record"),
                                "Compare steady segments against an independent reference."))
    status = "review" if findings else "no_flagged_pattern"
    if data.reliable.sum()<8:
        status = "insufficient_evidence"
    return Diagnosis(data,tuple(findings),status,rms)
