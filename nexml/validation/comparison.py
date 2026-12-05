"""Compare candidate actions using the EGFDR objective J(a).

A candidate is `acceptable` iff
    - J > 0 (worth deploying after cost and risk penalties),
    - raw gain >= min_performance_gain, and
    - the paired-bootstrap CI of the gain excludes zero (when available).
"""

from __future__ import annotations

import pandas as pd


def compare_candidates(
    results: list[dict], config, higher_is_better: bool = True, gain_scale: float = 1.0
) -> pd.DataFrame:
    """``gain_scale`` puts gains on a relative footing with the dimensionless risk
    and cost terms (pass |baseline| for MAE/RMSE; 1.0 for bounded scores)."""
    rows = []
    for r in results:
        gain = (
            (r["metric"] - r["baseline_metric"])
            if higher_is_better
            else (r["baseline_metric"] - r["metric"])
        )
        rel_gain = gain / gain_scale
        cost_norm = min(r["cost_seconds"] / 60.0, 1.0)
        j = rel_gain - config.cost_lambda * cost_norm - config.risk_lambda * r["risk"]

        gain_lo = r.get("gain_ci_lower")
        gain_hi = r.get("gain_ci_upper")
        ci_ok = True
        if gain_lo is not None and gain_lo == gain_lo:  # present and not NaN
            ci_ok = gain_lo > 0.0

        acceptable = bool(j > 0.0 and rel_gain >= config.min_performance_gain and ci_ok)

        rows.append(
            {
                "action": r["action"],
                "description": r["description"],
                "metric": r["metric"],
                "metric_ci_lower": r.get("metric_ci_lower", r["metric"]),
                "metric_ci_upper": r.get("metric_ci_upper", r["metric"]),
                "baseline_metric": r["baseline_metric"],
                "gain": gain,
                "gain_ci_lower": gain_lo if gain_lo is not None else float("nan"),
                "gain_ci_upper": gain_hi if gain_hi is not None else float("nan"),
                "cost_seconds": r["cost_seconds"],
                "risk": r["risk"],
                "J": j,
                "acceptable": acceptable,
            }
        )
    return pd.DataFrame(rows).sort_values("J", ascending=False).reset_index(drop=True)
