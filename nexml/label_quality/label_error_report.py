"""Assemble a label quality report."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_label_quality_report(
    noise_table: pd.DataFrame, consistency: dict, top_k: int = 5
) -> dict:
    if noise_table.empty:
        n_suspect = 0
        suspect_rate = 0.0
        top_suspects = []
    else:
        n_suspect = int(noise_table["suspect"].sum())
        suspect_rate = n_suspect / max(len(noise_table), 1)
        top_suspects = (
            noise_table[noise_table["suspect"]]
            .head(top_k)[["index", "given_label", "predicted_label", "confidence"]]
            .to_dict(orient="records")
        )
    return {
        "n_samples": int(len(noise_table)),
        "n_suspects": n_suspect,
        "suspect_rate": float(suspect_rate),
        "top_suspects": top_suspects,
        "consistency_score": consistency.get("consistency_score", float("nan")),
        "verdict": _verdict(suspect_rate, consistency.get("consistency_score", 1.0)),
    }


def _verdict(suspect_rate: float, consistency: float) -> str:
    if np.isnan(consistency):
        consistency = 1.0
    if suspect_rate > 0.10 or consistency < 0.7:
        return "poor"
    if suspect_rate > 0.03 or consistency < 0.85:
        return "moderate"
    return "good"
