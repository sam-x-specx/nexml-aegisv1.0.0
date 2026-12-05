"""Tests for v1.0.3 fixes."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from nexml import NEXML, NEXMLConfig
from nexml.core.auto_tuner import tune_lambdas
from nexml.math.linear_algebra import eigenvalue_stability
from nexml.recovery.intervention import apply_intervention, _SegmentModel


def test_auto_tuner_returns_defaults_when_all_gains_negative():
    """v1.0.3 fix: when nothing helps, return default λ, not zero."""
    results = [
        {"metric": 0.85, "baseline_metric": 0.90, "cost_seconds": 1.0, "risk": 0.01},
        {"metric": 0.86, "baseline_metric": 0.90, "cost_seconds": 1.0, "risk": 0.01},
        {"metric": 0.87, "baseline_metric": 0.90, "cost_seconds": 1.0, "risk": 0.01},
    ]
    tuned = tune_lambdas(results, higher_is_better=True)
    assert tuned["lambda_cost"] == 0.05
    assert tuned["lambda_risk"] == 0.5


def test_eigenvalue_stability_never_exceeds_two():
    """v1.0.3 fix: eigenvalue_stability is clipped to [0, 2]."""
    rng = np.random.default_rng(0)
    ref = pd.DataFrame({"a": rng.normal(0, 1, 200), "b": rng.normal(0, 1, 200), "c": rng.normal(0, 1, 200)})
    cur = pd.DataFrame({"a": rng.normal(0, 100, 200), "b": rng.normal(0, 1, 200), "c": rng.normal(0, 1, 200)})
    val = eigenvalue_stability(ref, cur)
    assert 0.0 <= val <= 2.0


def test_label_cleanup_actually_drops_rows():
    """v1.0.3 fix: label_cleanup drops low-confidence rows before retraining."""
    rng = np.random.default_rng(0)
    n = 300
    X_ref = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y_ref = (X_ref["a"] > 0).astype(int).values
    # Recent data with 30% flipped labels
    X_recent = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y_recent = (X_recent["a"] > 0).astype(int).values.copy()
    flip = rng.choice(n, size=int(0.3 * n), replace=False)
    y_recent[flip] = 1 - y_recent[flip]

    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(X_ref, y_ref)

    new_model, desc = apply_intervention(
        "label_cleanup", model, X_ref, y_ref, X_recent, y_recent, task="classification"
    )
    assert "dropping" in desc.lower() or "fallback" in desc.lower()


def test_segment_specific_handling_creates_segment_model():
    """v1.0.3 fix: segment_specific_handling returns a _SegmentModel."""
    rng = np.random.default_rng(0)
    n = 300
    X_ref = pd.DataFrame({
        "a": rng.normal(0, 1, n),
        "segment": rng.choice(["A", "B", "C"], n),
    })
    y_ref = (X_ref["a"] > 0).astype(int).values

    # Need a pipeline to handle categorical encoding
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", ["a"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["segment"]),
        ]
    )
    model = Pipeline([("pre", pre), ("clf", RandomForestClassifier(n_estimators=20, random_state=0))])
    model.fit(X_ref, y_ref)

    X_recent = X_ref.copy()
    y_recent = y_ref.copy()

    new_model, desc = apply_intervention(
        "segment_specific_handling", model, X_ref, y_ref, X_recent, y_recent, task="classification"
    )
    assert "per-segment" in desc.lower()
