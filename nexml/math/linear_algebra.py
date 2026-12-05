"""Linear algebra: PCA, SVD, spectral entropy, eigenvalue stability.

v1.0.3 changes:
    - eigenvalue_stability clipped to [0, 2] so the metric is interpretable.
    - Additional safety: skip when eigenvalue sums are wildly different
      (data scale mismatch), which would otherwise produce > 2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def pca_reconstruction_error(
    reference: pd.DataFrame, current: pd.DataFrame, n_components: int = 5
) -> float:
    num = reference.select_dtypes(include="number").dropna(axis=1, how="all").fillna(0.0)
    num_cur = current[num.columns].fillna(0.0)
    if num.shape[1] == 0 or len(num) < 2:
        return 0.0
    scaler = StandardScaler().fit(num)
    ref_scaled = scaler.transform(num)
    cur_scaled = scaler.transform(num_cur)
    max_components = max(1, ref_scaled.shape[1] - 1)
    n_components = min(n_components, max_components, max(1, len(ref_scaled) // 2))
    pca = PCA(n_components=n_components).fit(ref_scaled)
    cur_err = float(np.mean((cur_scaled - pca.inverse_transform(pca.transform(cur_scaled))) ** 2))
    # A low-rank PCA never reconstructs perfectly even on the reference itself, so
    # report the EXCESS over the reference's own error (0 when nothing changed).
    ref_err = float(np.mean((ref_scaled - pca.inverse_transform(pca.transform(ref_scaled))) ** 2))
    return max(0.0, cur_err - ref_err)


def spectral_entropy(signal: np.ndarray) -> float:
    signal = np.asarray(signal, dtype=float)
    if len(signal) < 8:
        return 0.0
    fft = np.fft.rfft(signal - signal.mean())
    psd = np.abs(fft) ** 2
    total = psd.sum()
    if total == 0:
        return 0.0
    p = psd / total
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def svd_dimensionality_score(reference: pd.DataFrame, current: pd.DataFrame) -> float:
    num_ref = reference.select_dtypes(include="number").fillna(0.0)
    num_cur = current[num_ref.columns].fillna(0.0)
    if num_ref.empty or len(num_ref) < 2 or len(num_cur) < 2:
        return 0.0
    s_ref = np.linalg.svd(num_ref.values, compute_uv=False)
    s_cur = np.linalg.svd(num_cur.values, compute_uv=False)
    k = min(len(s_ref), len(s_cur))
    s_ref, s_cur = s_ref[:k], s_cur[:k]
    ref_norm = s_ref / (s_ref.sum() + 1e-12)
    cur_norm = s_cur / (s_cur.sum() + 1e-12)
    return float(np.abs(ref_norm - cur_norm).sum())


def eigenvalue_stability(reference: pd.DataFrame, current: pd.DataFrame) -> float:
    num_ref = reference.select_dtypes(include="number").fillna(0.0)
    num_cur = current[num_ref.columns].fillna(0.0)
    if num_ref.shape[1] < 2 or len(num_ref) < 2 or len(num_cur) < 2:
        return 0.0
    scaler = StandardScaler().fit(num_ref)
    ref_z = scaler.transform(num_ref)
    cur_z = scaler.transform(num_cur)
    try:
        e_ref = np.linalg.eigvalsh(np.cov(ref_z, rowvar=False))
        e_cur = np.linalg.eigvalsh(np.cov(cur_z, rowvar=False))
    except np.linalg.LinAlgError:
        return 0.0
    k = min(len(e_ref), len(e_cur))
    e_ref = np.sort(e_ref[:k])[::-1]
    e_cur = np.sort(e_cur[:k])[::-1]
    # Both spectra should sum to ~n_features after standardization.
    # If they don't, the data scale is broken — bail out.
    sum_ref = np.sum(np.abs(e_ref)) + 1e-12
    sum_cur = np.sum(np.abs(e_cur)) + 1e-12
    if sum_cur / sum_ref > 10 or sum_ref / sum_cur > 10:
        return 2.0  # maximal instability flag
    raw = float(np.sum(np.abs(e_ref - e_cur)) / sum_ref)
    return float(np.clip(raw, 0.0, 2.0))
