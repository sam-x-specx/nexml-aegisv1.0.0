"""Annotation consistency checks."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


def check_annotation_consistency(
    X: pd.DataFrame, y: np.ndarray, task: str = "classification", k: int = 5
) -> dict:
    y = np.asarray(y)
    num = X.select_dtypes(include="number").fillna(0.0)
    if num.shape[1] == 0 or len(num) < k + 1:
        return {"consistency_score": float("nan"), "n_samples": len(y), "k": k}
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(num))).fit(num.values)
    _, idx = nn.kneighbors(num.values)
    agreements = []
    for i in range(len(y)):
        neighbor_labels = y[idx[i][1:]]
        if task == "classification":
            agreements.append(float(np.mean(neighbor_labels == y[i])))
        else:
            scale = np.std(y) + 1e-9
            agreements.append(float(np.mean(np.abs(neighbor_labels - y[i]) / scale < 0.5)))
    return {
        "consistency_score": float(np.mean(agreements)),
        "n_samples": len(y),
        "k": k,
    }
