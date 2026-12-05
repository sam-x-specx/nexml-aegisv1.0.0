"""Bootstrap confidence intervals (task- and metric-aware)."""

from __future__ import annotations

import numpy as np

from nexml.validation.performance import metric_fn


def _default_metric(task: str) -> str:
    return "f1" if task == "classification" else "mae"


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    task: str = "classification",
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    seed: int = 42,
    metric: str | None = None,
) -> dict:
    """Bootstrap CI of ``metric`` (default: f1 / mae) on one set of predictions."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    if n < 10:
        return {"point": float("nan"), "lower": float("nan"), "upper": float("nan")}

    fn = metric_fn(metric or _default_metric(task), task)
    scores = np.array(
        [fn(y_true[i], y_pred[i]) for i in (rng.integers(0, n, size=n) for _ in range(n_bootstrap))]
    )
    return {
        "point": float(scores.mean()),
        "lower": float(np.quantile(scores, alpha / 2)),
        "upper": float(np.quantile(scores, 1 - alpha / 2)),
    }


def paired_gain_ci(
    y_true: np.ndarray,
    baseline_pred: np.ndarray,
    new_pred: np.ndarray,
    task: str = "classification",
    metric: str | None = None,
    higher_is_better: bool = True,
    n_bootstrap: int = 300,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict:
    """Bootstrap CI of the *improvement* of ``new_pred`` over ``baseline_pred``.

    Both models are scored on the same resampled rows, so the interval answers
    "is the gain real?" (positive = better, regardless of metric direction).
    """
    y_true = np.asarray(y_true)
    baseline_pred, new_pred = np.asarray(baseline_pred), np.asarray(new_pred)
    n = len(y_true)
    if n < 10:
        return {"lower": float("nan"), "upper": float("nan")}

    fn = metric_fn(metric or _default_metric(task), task)
    sign = 1.0 if higher_is_better else -1.0
    rng = np.random.default_rng(seed)
    gains = np.empty(n_bootstrap)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        gains[b] = sign * (fn(y_true[idx], new_pred[idx]) - fn(y_true[idx], baseline_pred[idx]))
    return {
        "lower": float(np.quantile(gains, alpha / 2)),
        "upper": float(np.quantile(gains, 1 - alpha / 2)),
    }


def conformal_interval(
    calibration_scores: np.ndarray, new_score: float, alpha: float = 0.05
) -> tuple[float, float]:
    cal = np.sort(np.asarray(calibration_scores, dtype=float))
    n = len(cal)
    if n == 0:
        return (new_score, new_score)
    q_idx = int(np.ceil((n + 1) * (1 - alpha))) - 1
    q_idx = min(max(q_idx, 0), n - 1)
    q = cal[q_idx]
    return (new_score - q, new_score + q)
