"""Concept drift detection using rolling performance on labeled data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.metrics import f1_score, mean_absolute_error


def detect_concept_drift(
    y_true: np.ndarray, y_pred: np.ndarray, task: str = "classification", window: int = 200
) -> pd.DataFrame:
    n = len(y_true)
    if n < window * 2:
        raise ValueError(f"Need at least {window * 2} labeled samples.")
    rows = []
    for start in range(0, n - window + 1, window):
        end = start + window
        yt, yp = y_true[start:end], y_pred[start:end]
        if task == "classification":
            metric = f1_score(yt, yp, average="weighted", zero_division=0)
            name = "f1"
        else:
            metric = mean_absolute_error(yt, yp)
            name = "mae"
        rows.append({"chunk": len(rows), "start": start, "end": end, name: float(metric)})
    result = pd.DataFrame(rows)
    if len(result) >= 2:
        first = result[name].iloc[: max(1, len(result) // 2)].mean()
        last = result[name].iloc[max(1, len(result) // 2):].mean()
        if name == "f1":
            drift_detected = bool(first - last > 0.05)
        else:
            drift_detected = bool(last - first > 0.05)
        result.attrs["drift_detected"] = drift_detected
        result.attrs["reference_mean"] = float(first)
        result.attrs["recent_mean"] = float(last)
    return result


def detect_label_shift(
    reference_y: np.ndarray,
    new_y: np.ndarray,
    task: str = "classification",
    alpha: float = 0.05,
    min_effect: float = 0.05,
) -> dict:
    """Detect a change in the target distribution (label / prior shift).

    Classification: chi-square test on class counts; effect size is the total
    variation distance between class proportions. Regression: KS test on the
    target; effect size is the KS statistic. A shift is reported only when it
    is both significant and larger than ``min_effect``.

    Note this finds P(y) changing. It cannot tell label noise apart from a real
    rate change, nor detect P(y|x) changing while P(y) stays put.
    """
    ref, new = np.asarray(reference_y), np.asarray(new_y)
    if len(ref) < 10 or len(new) < 10:
        return {"shift_detected": False, "reason": "insufficient samples"}

    if task == "classification":
        classes = np.union1d(np.unique(ref), np.unique(new))
        ref_counts = np.array([(ref == c).sum() for c in classes])
        new_counts = np.array([(new == c).sum() for c in classes])
        ref_p, new_p = ref_counts / ref_counts.sum(), new_counts / new_counts.sum()
        effect = float(0.5 * np.abs(ref_p - new_p).sum())
        try:
            p_value = float(chi2_contingency(np.vstack([ref_counts, new_counts]))[1])
        except ValueError:
            p_value = 1.0
        out = {
            "kind": "classification",
            "classes": [c.item() if hasattr(c, "item") else c for c in classes],
            "reference_rates": [float(x) for x in ref_p],
            "new_rates": [float(x) for x in new_p],
        }
    else:
        res = ks_2samp(ref.astype(float), new.astype(float))
        effect, p_value = float(res.statistic), float(res.pvalue)
        out = {
            "kind": "regression",
            "reference_mean": float(np.mean(ref)),
            "new_mean": float(np.mean(new)),
        }
    out.update(
        effect_size=effect,
        p_value=p_value,
        shift_detected=bool(p_value < alpha and effect >= min_effect),
    )
    return out
