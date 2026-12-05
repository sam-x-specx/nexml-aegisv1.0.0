"""Graph-based root-cause analysis with PageRank."""

from __future__ import annotations

import numpy as np
import pandas as pd


def graph_root_cause(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_scores: dict[str, float],
    threshold: float = 0.3,
    damping: float = 0.85,
    iterations: int = 50,
) -> pd.DataFrame:
    num = reference.select_dtypes(include="number").fillna(0.0)
    if num.shape[1] < 2:
        return pd.DataFrame(columns=["feature", "pagerank", "drift_score", "cause_rank"])
    corr = num.corr().abs().values
    cols = list(num.columns)
    adj = (corr > threshold).astype(float)
    np.fill_diagonal(adj, 0)
    n = len(cols)
    d = np.array([drift_scores.get(c, 0.0) for c in cols], dtype=float)
    if d.sum() == 0:
        d = np.ones(n) / n
    else:
        d = d / d.sum()
    p = np.ones(n) / n
    for _ in range(iterations):
        out_degree = adj.sum(axis=1)
        out_degree[out_degree == 0] = 1.0
        p = (1 - damping) * d + damping * (adj.T @ (p / out_degree))
        p = p / (p.sum() + 1e-12)
    result = pd.DataFrame(
        {
            "feature": cols,
            "pagerank": p,
            "drift_score": [drift_scores.get(c, 0.0) for c in cols],
        }
    )
    result["cause_rank"] = result["pagerank"].rank(ascending=False).astype(int)
    return result.sort_values("pagerank", ascending=False).reset_index(drop=True)
