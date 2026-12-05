"""Numerical and categorical drift detection with effect sizes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp


def detect_numerical_drift(
    reference: pd.DataFrame, current: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    rows = []
    for col in reference.select_dtypes(include="number").columns:
        if col not in current.columns:
            continue
        ref = reference[col].dropna().values
        cur = current[col].dropna().values
        if len(ref) < 5 or len(cur) < 5:
            continue
        stat, p = ks_2samp(ref, cur)
        rows.append(
            {
                "feature": col,
                "statistic": float(stat),
                "p_value": float(p),
                "significant": bool(p < alpha),
                "effect_size_label": _label_effect_size(stat),
                "kind": "numerical",
            }
        )
    cols = ["feature", "statistic", "p_value", "significant", "effect_size_label", "kind"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("statistic", ascending=False).reset_index(drop=True)


def detect_categorical_drift(
    reference: pd.DataFrame, current: pd.DataFrame, alpha: float = 0.05
) -> pd.DataFrame:
    rows = []
    for col in reference.select_dtypes(include=["object", "category", "bool"]).columns:
        if col not in current.columns:
            continue
        ref = reference[col].astype(str).fillna("__NA__")
        cur = current[col].astype(str).fillna("__NA__")
        categories = sorted(set(ref.unique()) | set(cur.unique()))
        ref_counts = ref.value_counts().reindex(categories, fill_value=0)
        cur_counts = cur.value_counts().reindex(categories, fill_value=0)
        table = np.vstack([ref_counts.values, cur_counts.values])
        table = table[:, table.sum(axis=0) > 0]
        if table.shape[1] < 2:
            continue
        try:
            chi2, p, _, _ = chi2_contingency(table)
        except ValueError:
            continue
        n = table.sum()
        cramers_v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))) if n > 0 else 0.0
        rows.append(
            {
                "feature": col,
                "statistic": cramers_v,
                "p_value": float(p),
                "significant": bool(p < alpha),
                "effect_size_label": _label_effect_size(cramers_v),
                "unseen_categories": sorted(set(cur.unique()) - set(ref.unique())),
                "kind": "categorical",
            }
        )
    cols = ["feature", "statistic", "p_value", "significant", "effect_size_label", "unseen_categories", "kind"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("statistic", ascending=False).reset_index(drop=True)


def _label_effect_size(value: float) -> str:
    if value < 0.10:
        return "negligible"
    if value < 0.30:
        return "small"
    if value < 0.50:
        return "medium"
    return "large"
