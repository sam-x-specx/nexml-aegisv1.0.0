"""Frequency-domain drift detection using the Fourier Transform."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nexml.math.linear_algebra import spectral_entropy


def detect_spectral_drift(
    reference_series: np.ndarray, current_series: np.ndarray, alpha: float = 0.05
) -> dict:
    ref = _to_uniform(reference_series)
    cur = _to_uniform(current_series)
    if len(ref) < 8 or len(cur) < 8:
        return {"drift_detected": False, "reason": "insufficient signal length"}

    ref_fft = np.fft.rfft(ref - ref.mean())
    cur_fft = np.fft.rfft(cur - cur.mean())
    k = min(len(ref_fft), len(cur_fft))
    ref_psd = np.abs(ref_fft[:k]) ** 2
    cur_psd = np.abs(cur_fft[:k]) ** 2
    ref_norm = ref_psd / (ref_psd.sum() + 1e-12)
    cur_norm = cur_psd / (cur_psd.sum() + 1e-12)
    spectral_distance = float(np.sqrt(np.sum((np.sqrt(ref_norm) - np.sqrt(cur_norm)) ** 2)))

    ref_entropy = spectral_entropy(ref)
    cur_entropy = spectral_entropy(cur)
    entropy_change = float(abs(ref_entropy - cur_entropy))
    ref_peak = int(np.argmax(ref_psd))
    cur_peak = int(np.argmax(cur_psd))

    return {
        "spectral_distance": spectral_distance,
        "reference_entropy": ref_entropy,
        "current_entropy": cur_entropy,
        "entropy_change": entropy_change,
        "dominant_frequency_shift": int(cur_peak - ref_peak),
        "drift_detected": bool(spectral_distance > 0.3 or entropy_change > 0.5),
    }


def _to_uniform(series) -> np.ndarray:
    arr = np.asarray(pd.Series(series).dropna(), dtype=float)
    if len(arr) == 0:
        return arr
    nans = np.isnan(arr)
    if nans.any() and (~nans).any():
        idx = np.arange(len(arr))
        arr[nans] = np.interp(idx[nans], idx[~nans], arr[~nans])
    return arr
