"""Confidence-learning-based label noise detection for classification,
residual-quantile detection for regression.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import KFold, StratifiedKFold


def detect_label_noise(
    model,
    X: pd.DataFrame,
    y: np.ndarray,
    task: str = "classification",
    n_splits: int = 5,
    threshold: float = 0.3,
    seed: int = 42,
) -> pd.DataFrame:
    y = np.asarray(y)
    n = len(y)
    empty_cols = ["index", "given_label", "predicted_label", "confidence", "margin", "suspect"]
    if n < n_splits * 2:
        return pd.DataFrame(columns=empty_cols)

    if task == "classification":
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X, y)
    else:
        splitter = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(X)

    oof_pred = np.zeros(n, dtype=object)
    oof_conf = np.zeros(n, dtype=float)
    oof_margin = np.zeros(n, dtype=float)

    for train_idx, val_idx in splitter:
        m = clone(model)
        m.fit(X.iloc[train_idx], y[train_idx])
        X_val = X.iloc[val_idx]
        
        if task == "classification" and hasattr(m, "predict_proba"):
            probs = m.predict_proba(X_val)
            preds = m.classes_[np.argmax(probs, axis=1)]
            confs = np.max(probs, axis=1)
            if probs.shape[1] >= 2:
                sorted_p = np.sort(probs, axis=1)
                margins = sorted_p[:, -1] - sorted_p[:, -2]
            else:
                margins = confs.copy()
        else:
            preds = m.predict(X_val)
            # For regression, we don't have probabilities. Use normalized residual as proxy.
            residuals = np.abs(y[val_idx] - preds)
            
            # Use the 95th percentile to prevent extreme outliers from
            # squashing the confidence of everything else down to 0.
            cutoff = np.percentile(residuals, 95) if len(residuals) > 0 else 1.0
            confs = 1.0 - (residuals / (cutoff + 1e-9))
            
            # Never allow confidence to be exactly 0.000 (clamp to 0.01)
            confs = np.clip(confs, 0.01, 1.0)
            margins = np.abs(residuals - np.mean(residuals))
            
        oof_pred[val_idx] = preds
        oof_conf[val_idx] = confs
        oof_margin[val_idx] = margins

    result = pd.DataFrame(
        {
            "index": np.arange(n),
            "given_label": y,
            "predicted_label": oof_pred,
            "confidence": oof_conf,
            "margin": oof_margin,
        }
    )
    if task == "classification":
        disagree = result["given_label"].astype(str) != result["predicted_label"].astype(str)
        # A label is suspect when the out-of-fold model DISAGREES with it AND is
        # confident about its own prediction. (Previously inverted: it flagged
        # disagreements where the model was unsure, i.e. coin flips.)
        confident = result["confidence"] >= (1.0 - threshold)
        result["suspect"] = disagree & confident
    else:
        residuals = np.abs(
            result["given_label"].astype(float) - result["predicted_label"].astype(float)
        )
        # Robust outlier rule (median + 3.5 scaled MADs). A fixed top-q% quantile
        # would flag q% of rows even for perfectly clean labels.
        med = float(np.median(residuals)) if len(residuals) else 0.0
        mad = float(np.median(np.abs(residuals - med))) * 1.4826 if len(residuals) else 0.0
        cutoff = med + 3.5 * max(mad, 1e-12)
        result["suspect"] = residuals > cutoff
    return result.sort_values(["suspect", "confidence"], ascending=[False, True]).reset_index(drop=True)
