"""Missing-value and unseen-category quality checks."""

from __future__ import annotations

import pandas as pd


def detect_quality_issues(
    reference: pd.DataFrame, current: pd.DataFrame, missing_increase_threshold: float = 0.05
) -> pd.DataFrame:
    rows = []
    for col in reference.columns:
        if col not in current.columns:
            continue
        ref_missing = float(reference[col].isna().mean())
        cur_missing = float(current[col].isna().mean())
        delta = cur_missing - ref_missing
        if delta >= missing_increase_threshold:
            rows.append(
                {
                    "feature": col,
                    "issue": "missing_value_increase",
                    "reference_rate": ref_missing,
                    "current_rate": cur_missing,
                    "delta": delta,
                }
            )
        if reference[col].dtype == object or str(reference[col].dtype) == "category":
            ref_cats = set(reference[col].dropna().astype(str).unique())
            cur_cats = set(current[col].dropna().astype(str).unique())
            unseen = cur_cats - ref_cats
            if unseen:
                rows.append(
                    {
                        "feature": col,
                        "issue": "unseen_categories",
                        "reference_rate": None,
                        "current_rate": None,
                        "delta": float(len(unseen)),
                        "unseen": sorted(unseen)[:10],
                    }
                )
    return pd.DataFrame(rows)
