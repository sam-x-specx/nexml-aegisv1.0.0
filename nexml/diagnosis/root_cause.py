"""Evidence aggregation."""

from __future__ import annotations

import pandas as pd


def aggregate_evidence(
    feature_evidence: pd.DataFrame,
    segment_table: pd.DataFrame,
    quality_table: pd.DataFrame,
    top_k: int = 5,
) -> dict:
    top_features = (
        feature_evidence.head(top_k).to_dict(orient="records")
        if not feature_evidence.empty
        else []
    )
    degraded_segments = (
        segment_table[segment_table["delta"] < -0.05].head(top_k).to_dict(orient="records")
        if not segment_table.empty
        else []
    )
    quality_issues = quality_table.to_dict(orient="records") if not quality_table.empty else []
    return {
        "top_features": top_features,
        "degraded_segments": degraded_segments,
        "quality_issues": quality_issues,
    }
