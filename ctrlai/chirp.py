"""Estimate L = Y/E from a reference chirp in simulated unity negative feedback."""
import control as ct
import numpy as np
from scipy.signal import chirp
from scipy.signal.windows import tukey



def sweep(loop, low, high):
    """Return angular frequency, estimated loop response and model response."""
    if not 0 < low < high < np.inf:
        raise ValueError("Expected 0 < low < high in rad/s")
    if not loop.issiso() or loop.dt != 0:
        raise ValueError("Expected a continuous SISO return ratio")
    closed = ct.feedback(loop)
    decay = -max(closed.poles().real)
    if not decay > 0:
        raise ValueError("A stable closed loop is required")

    # Sweep beyond both band edges and let the slowest mode decay before FFT.
    dt = 2 * np.pi / (100 * high)
    duration = 12 * 2 * np.pi / low
    tail = 20 / decay
    if (duration + tail) / dt > 500_000:
        raise ValueError("Narrow the band or split it into shorter sweeps")
    t = np.arange(0, duration + tail, dt)
    active = t < duration
    r = np.zeros_like(t)
    r[active] = tukey(active.sum(), .1) * chirp(
        t[active], low / (4*np.pi), duration, high / np.pi, method="logarithmic")
    y = np.asarray(ct.forced_response(closed, t, r).outputs)
    # Y/R is the closed-loop response. The controller sees E = R - Y.
    error = np.fft.rfft(r - y)
    output = np.fft.rfft(y)
    w = 2 * np.pi * np.fft.rfftfreq(len(t), dt)
    valid = (w >= low) & (w <= high) & (abs(error) > 1e-6 * abs(error).max())
    if valid.sum() < 2:
        raise ValueError("Insufficient excitation in the requested band")
    return w[valid], output[valid] / error[valid], np.asarray(loop(1j*w[valid]))
