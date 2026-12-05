"""Bayesian evidence accumulation for feature-level failure probability.

v1.0.9: Explicitly casts to float64 before rounding to prevent NumPy 
'object' dtype errors on datasets with latent NaNs (e.g., Iris).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def bayesian_feature_probabilities(
    drift_table: pd.DataFrame, prior_weight: float = 1.0, prior_strength: int = 5
) -> pd.DataFrame:
    if drift_table.empty:
        return drift_table.assign(cause_probability=[])
        
    df = drift_table.copy()
    
    # Force scores to be pure float64 to prevent dtype=object issues
    scores = df["statistic"].fillna(0.0).clip(0, 1).astype(np.float64).values
    
    mean_score = float(np.clip(scores.mean(), 1e-3, 1 - 1e-3))
    alpha_prior = prior_strength * mean_score + 1
    beta_prior = prior_strength * (1 - mean_score) + 1
    
    alpha_post = alpha_prior + prior_weight * scores
    beta_post = beta_prior + prior_weight * (1 - scores)
    
    # Add a tiny pseudo-count (0.1) to the numerator and denominator.
    # This prevents the math from ever outputting exactly 1.0000 (absolute certainty)
    # which occurs when only one feature drifts and absorbs all the probability mass.
    probs = (alpha_post + 0.1) / (alpha_post + beta_post + 0.2)
    
    total = probs.sum() or 1.0
    
    # Force the final normalized array to float64 before rounding to prevent
    # the 'float object has no attribute rint' crash on object arrays.
    final_probs = np.array(probs / total, dtype=np.float64).round(4)
    df["cause_probability"] = final_probs
    
    return df.sort_values("cause_probability", ascending=False).reset_index(drop=True)
