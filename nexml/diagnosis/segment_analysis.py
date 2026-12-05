"""Segment-level error comparison."""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error


def analyze_segments(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    y_ref,
    pred_ref,
    y_cur,
    pred_cur,
    task: str = "classification",
    max_segments: int = 5,
) -> pd.DataFrame:
    rows = []
    for col in reference.select_dtypes(include=["object", "category", "bool"]).columns:
        if col not in current.columns:
            continue
        try:
            categories = pd.concat([reference[col], current[col]]).dropna().unique()
        except Exception:
            continue
        for cat in list(categories)[:max_segments]:
            ref_mask = (reference[col] == cat).values
            cur_mask = (current[col] == cat).values
            if ref_mask.sum() < 10 or cur_mask.sum() < 10:
                continue
            if task == "classification":
                ref_score = f1_score(y_ref[ref_mask], pred_ref[ref_mask], average="weighted", zero_division=0)
                cur_score = f1_score(y_cur[cur_mask], pred_cur[cur_mask], average="weighted", zero_division=0)
            else:
                ref_score = -mean_absolute_error(y_ref[ref_mask], pred_ref[ref_mask])
                cur_score = -mean_absolute_error(y_cur[cur_mask], pred_cur[cur_mask])
            rows.append(
                {
                    "feature": col,
                    "segment": str(cat),
                    "reference_score": float(ref_score),
                    "current_score": float(cur_score),
                    "delta": float(cur_score - ref_score),
                }
            )
    cols = ["feature", "segment", "reference_score", "current_score", "delta"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows).sort_values("delta").reset_index(drop=True)
