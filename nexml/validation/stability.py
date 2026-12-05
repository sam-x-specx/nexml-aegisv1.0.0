"""Stability / risk estimation with task-aware normalization."""

from __future__ import annotations

import numpy as np


def compute_stability_risk(
    scores: list[float],
    reference_score: float,
    higher_is_better: bool = True,
    scale: float | None = None,
) -> float:
    """Dimensionless instability of ``scores`` (chunk metrics) vs ``reference_score``.

    ``scale`` divides the result. Default |reference_score| suits unbounded error
    metrics (MAE/RMSE). For bounded 0-1 scores (F1, accuracy...) pass 1.0:
    dividing by a baseline near 0 (e.g. F1 = 0.02) would inflate risk 50x.
    """
    if not scores:
        return 0.0
    arr = np.array(scores, dtype=float)
    spread = float(np.std(arr))  # same units as the metric (variance would be squared units)
    if higher_is_better:
        below = np.clip(reference_score - arr, 0, None)
    else:
        below = np.clip(arr - reference_score, 0, None)
    penalty = float(below.max()) if len(below) else 0.0
    if scale is None:
        scale = abs(reference_score)
    return (spread + penalty) / (scale + 1e-9)


def compute_paired_stability_risk(
    chunk_gains: list[float], scale: float = 1.0
) -> float:
    """Risk of a candidate from its per-chunk gain over the baseline.

    ``chunk_gains[i]`` is (candidate - baseline) on the same validation chunk,
    signed so that positive = better. Pairing cancels chunk difficulty, which
    otherwise dominates the spread of small chunks. Risk = how much the gain
    varies across chunks + how badly the worst chunk got worse than baseline,
    divided by ``scale`` to make it dimensionless.
    """
    arr = np.asarray([g for g in chunk_gains if g == g], dtype=float)
    if arr.size == 0:
        return 0.0
    worst_loss = float(max(0.0, -arr.min()))
    return (float(np.std(arr)) + worst_loss) / (scale + 1e-9)
