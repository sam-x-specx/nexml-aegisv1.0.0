"""Feature-level evidence ranking."""

from __future__ import annotations

import pandas as pd


def rank_features_by_evidence(
    drift_table: pd.DataFrame, importance: pd.Series | None, config
) -> pd.DataFrame:
    if drift_table.empty:
        return pd.DataFrame(
            columns=["feature", "statistic", "drift_score", "importance", "evidence_score"]
        )
    df = drift_table.copy()
    max_stat = df["statistic"].max() or 1.0
    df["drift_score"] = df["statistic"] / max_stat
    if importance is None:
        df["importance"] = 1.0
    else:
        imp = importance.reindex(df["feature"]).fillna(0.0).astype(float)
        denom = imp.max() or 1.0
        df["importance"] = imp.values / denom
    df["evidence_score"] = (
        config.drift_weight * df["drift_score"] + config.importance_weight * df["importance"]
    )
    return df.sort_values("evidence_score", ascending=False).reset_index(drop=True)
