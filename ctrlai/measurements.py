"""Experimental frequency-response estimation from uniformly sampled records."""
from dataclasses import dataclass

import numpy as np
from scipy.signal import csd, welch


@dataclass(frozen=True)
class Spectrum:
    omega: np.ndarray
    response: np.ndarray
    coherence: np.ndarray | None
    reliable: np.ndarray
    path: str
    sampling_frequency: float
    samples: int
    warnings: tuple[str, ...]

    @property
    def reliable_pairs(self):
        return self.omega[self.reliable], self.response[self.reliable]


def records(reference, output, sampling_frequency):
    x,y = np.asarray(reference,float),np.asarray(output,float)
    if (x.ndim != 1 or x.shape != y.shape or len(x)<128
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(sampling_frequency) or sampling_frequency<=0):
        raise ValueError("Expected paired finite vectors of at least 128 samples and positive Hz")
    return x,y


def analyze(reference, output, sampling_frequency, *, excitation="chirp", path="tracking",
            band=None, feedforward=False):
    """Estimate output/input or, only for classical unity feedback, output/error."""
    x,y = records(reference,output,sampling_frequency)
    if path not in ("tracking","plant","loop"):
        raise ValueError("Choose tracking, plant or loop")
    if path == "loop":
        if feedforward:
            raise ValueError("Reference feedforward invalidates the output/error estimator")
        x = x-y
    if np.ptp(x) == 0:
        raise ValueError("No varying excitation")
    if excitation == "chirp":
        a,b = np.fft.rfft(x),np.fft.rfft(y)
        f = np.fft.rfftfreq(len(x),1/sampling_frequency)
        power, cross, coh = abs(a)**2, b*a.conj(), None
    elif excitation == "broadband":
        opts = dict(fs=sampling_frequency,nperseg=min(4096,len(x)//4))
        f,power = welch(x,**opts)
        _,cross = csd(x,y,**opts)
        _,py = welch(y,**opts)
        coh = np.clip(abs(cross)**2 / np.maximum(power*py,1e-250),0,1)
    else:
        raise ValueError("Expected chirp or broadband")
    omega = 2*np.pi*f
    keep = (f>0) & (f<sampling_frequency/2)
    if band is not None:
        low,high = band
        if not 0 < low < high <= np.pi*sampling_frequency:
            raise ValueError("Expected band in rad/s below Nyquist")
        keep &= (omega>=low) & (omega<=high)
    valid = power > power[1:].max()*1e-8
    h = np.divide(cross,power,out=np.full_like(cross,np.nan),where=valid)
    if coh is not None:
        valid &= coh>=.8
    if keep.sum()<2:
        raise ValueError("Insufficient frequency resolution")
    warnings = []
    if valid[keep].mean()<.8:
        warnings.append("weak_excitation_or_coherence")
    if coh is None:
        warnings.append("single_record_no_coherence")
    return Spectrum(omega[keep],h[keep],None if coh is None else coh[keep],
                    valid[keep],path,sampling_frequency,len(x),tuple(warnings))
