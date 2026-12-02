"""Physiological labels of one window, from the contact-sensor channels returned by ground_truth.py.

The rules are the benchmark's (PsyPhys-Bench, Sec. 3.2 and the supplement):
  heart rate        spectral peak of the BVP in 0.7-3.5 Hz with a second-harmonic check
  respiration rate  spectral peak of the belt signal in 0.1-0.7 Hz
  SpO2              oximeter mean over the window after removing sentinel readings
The waveform is resampled on its median sample step inside [start, end), linearly detrended, and its Hann-windowed
periodogram is zero-padded to 60 s. Which windows are test items (signal-quality, face and device checks) is fixed
by the index; this module only computes the value. Values are rounded to 2 decimals, as in the benchmark.
"""
import numpy as np
from scipy.signal import detrend, periodogram

BANDS = {'heart_rate': (0.7, 3.5), 'respiration_rate': (0.1, 0.7)}
CHANNEL = {'heart_rate': 'bvp', 'respiration_rate': 'resp', 'oxygen_saturation': 'spo2'}


def _sorted_unique(times, values):
    """Samples in time order with repeated timestamps dropped (VitalVideo repeats some PPG timestamps)."""
    order = np.argsort(times, kind='stable')
    times, values = times[order], values[order]
    keep = np.r_[True, np.diff(times) > 0]
    return times[keep], values[keep]


def _autocorr_rate(x, fs, low, high):
    x = x - x.mean()
    corr = np.correlate(x, x, 'full')[len(x) - 1:]
    corr /= corr[0] + 1e-12
    lo, hi = max(1, int(fs / high)), min(len(corr) - 1, int(fs / low))
    if lo >= hi:
        return None
    return float(fs / (lo + int(np.argmax(corr[lo:hi + 1]))) * 60)


def waveform_rate(times, values, start, end, task):
    times, values = _sorted_unique(np.asarray(times, float), np.asarray(values, float))
    step = float(np.median(np.diff(times)))
    inside = (times >= start) & (times < end)
    x = detrend(np.interp(np.arange(start, end, step), times[inside], values[inside]), type='linear')
    fs = 1 / step
    low, high = BANDS[task]
    freq, power = periodogram(x, fs=fs, window='hann', detrend=False, nfft=max(len(x), int(np.ceil(60 / step))))
    band = (freq >= low) & (freq <= high)
    peak = float(freq[band][np.argmax(power[band])])
    value = peak * 60
    if task == 'heart_rate' and peak / 2 >= low:
        half = np.argmin(np.abs(freq - peak / 2))
        ratio = float(power[half] / (power[band].max() + 1e-12))
        auto = _autocorr_rate(x, fs, low, high)
        if ratio >= 0.25 and auto is not None and abs(auto - peak * 30) < abs(auto - peak * 60):
            value = peak * 30
    return value


def spo2_mean(times, values, start, end):
    times, values = np.asarray(times, float), np.asarray(values, float)
    window = (times >= start) & (times < end)
    v = values[window]
    bad = (v > 100) | (v <= 1) | (v == 127) | ~np.isfinite(v)        # device placeholder readings
    return float(v[~bad].mean())


def label(channels, task, start, end):
    """Label of one window; channels is a ground_truth reader's output."""
    times, values = channels[CHANNEL[task]]
    if task == 'oxygen_saturation':
        value = spo2_mean(times, values, start, end)
    else:
        value = waveform_rate(times, values, start, end, task)
    return round(float(value), 2)
