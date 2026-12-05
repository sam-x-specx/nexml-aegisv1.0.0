"""Tests for v1.0.5 fixes."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from nexml import NEXML, NEXMLConfig
from nexml.reporting.reports import build_report


def _toy(seed=0, shift=False, n=500):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        "a": rng.normal(0 if not shift else 3.0, 1.0, n),
        "b": rng.integers(0, 5, n),
    })
    y = (X["a"] + rng.normal(0, 0.5, n) > 0).astype(int)
    return X, y.values


def test_chunked_stability_produces_nonzero_risk():
    """v1.0.5: risk > 0 when validation data is chunked."""
    X_ref, y_ref = _toy(seed=0)
    X_new, y_new = _toy(seed=1, shift=True)
    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(X_ref, y_ref)
    engine = NEXML(model=model, task="classification",
                   config=NEXMLConfig(task="classification", auto_tune=False))
    engine.fit(X_ref, y_ref)
    report = engine.analyze(
        new_data=X_new, new_target=y_new,
        recent_labeled_data=X_new, recent_labeled_target=y_new,
        validation_data=X_new, validation_target=y_new,
    )
    # At least one action should have non-zero risk now
    risks = [v["risk"] for v in report.validation if v["metric"] == v["metric"]]
    assert any(r > 0 for r in risks), f"All risks zero: {risks}"


def test_recommended_action_is_single_winner():
    """v1.0.5: exactly one action is tagged recommended."""
    X_ref, y_ref = _toy(seed=0)
    X_new, y_new = _toy(seed=1, shift=True)
    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(X_ref, y_ref)
    engine = NEXML(model=model, task="classification",
                   config=NEXMLConfig(task="classification", auto_tune=False))
    engine.fit(X_ref, y_ref)
    report = engine.analyze(
        new_data=X_new, new_target=y_new,
        recent_labeled_data=X_new, recent_labeled_target=y_new,
        validation_data=X_new, validation_target=y_new,
    )
    recommended = [v for v in report.validation if v.get("recommended")]
    if report.validation_status == "validated":
        assert len(recommended) == 1, f"Expected 1 recommended, got {len(recommended)}"


def test_lambda_source_flag():
    """v1.0.5: metadata reports lambda_source as tuned or default."""
    X_ref, y_ref = _toy(seed=0)
    X_new, y_new = _toy(seed=1, shift=True)
    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(X_ref, y_ref)
    engine = NEXML(model=model, task="classification")
    engine.fit(X_ref, y_ref)
    report = engine.analyze(
        new_data=X_new, new_target=y_new,
        recent_labeled_data=X_new, recent_labeled_target=y_new,
        validation_data=X_new, validation_target=y_new,
    )
    src = report.metadata["lambda_source"]
    assert src == "tuned" or src.startswith("default")


def test_recommended_action_property():
    """v1.0.5: report.recommended_action returns the winner dict or None."""
    validation = [
        {"action": "a", "acceptable": True, "recommended": True,
         "metric": 0.9, "baseline_metric": 0.8, "gain": 0.1, "risk": 0.0, "J": 0.1, "cost_seconds": 1.0, "metric_ci_lower": 0.85, "metric_ci_upper": 0.95},
        {"action": "b", "acceptable": True, "recommended": False,
         "metric": 0.85, "baseline_metric": 0.8, "gain": 0.05, "risk": 0.0, "J": 0.05, "cost_seconds": 1.0, "metric_ci_lower": 0.80, "metric_ci_upper": 0.90},
    ]
    report = build_report({"top_features": []}, ["a", "b"], validation)
    assert report.recommended_action is not None
    assert report.recommended_action["action"] == "a"
