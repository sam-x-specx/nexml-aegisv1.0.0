"""Information-theoretic feature ranking: entropy, KL, mutual information."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def information_ranking(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    target: np.ndarray | None,
    task: str = "classification",
) -> pd.DataFrame:
    rows = []
    for col in reference.select_dtypes(include="number").columns:
        ref = reference[col].dropna().values
        cur = current[col].dropna().values
        if len(ref) < 10 or len(cur) < 10:
            continue
        h_ref = _entropy(ref)
        h_cur = _entropy(cur)
        delta_h = abs(h_cur - h_ref)
        kl = _kl_divergence(ref, cur)

        mi = 0.0
        if target is not None and col in reference.columns and len(target) == len(reference):
            try:
                if task == "classification":
                    mi = float(mutual_info_classif(reference[[col]].fillna(0), target, random_state=0)[0])
                else:
                    mi = float(mutual_info_regression(reference[[col]].fillna(0), target, random_state=0)[0])
            except Exception:
                mi = 0.0

        rows.append(
            {
                "feature": col,
                "entropy_change": delta_h,
                "kl_divergence": kl,
                "mutual_info": mi,
                "information_score": float(delta_h + kl + mi) / 3.0,
            }
        )
    cols = ["feature", "entropy_change", "kl_divergence", "mutual_info", "information_score"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("information_score", ascending=False).reset_index(drop=True)


def _entropy(values: np.ndarray, bins: int = 30) -> float:
    if len(values) < 2:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, density=False)
    p = hist / max(hist.sum(), 1)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _kl_divergence(ref: np.ndarray, cur: np.ndarray, bins: int = 30) -> float:
    if len(ref) < 2 or len(cur) < 2:
        return 0.0
    lo = min(ref.min(), cur.min())
    hi = max(ref.max(), cur.max())
    if lo == hi:
        return 0.0
    ref_hist, _ = np.histogram(ref, bins=bins, range=(lo, hi), density=False)
    cur_hist, _ = np.histogram(cur, bins=bins, range=(lo, hi), density=False)
    p = (ref_hist + 1e-9) / (ref_hist.sum() + 1e-9 * bins)
    q = (cur_hist + 1e-9) / (cur_hist.sum() + 1e-9 * bins)
    return float(np.sum(p * np.log(p / q)))
