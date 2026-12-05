"""Regression tests for NEXML."""

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

from nexml import NEXML, NEXMLConfig
from nexml.validation.conformal import bootstrap_metric_ci
from nexml.validation.stability import compute_stability_risk


def _raw_toy_regression(seed=0, shift=False, n=400):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "a": rng.normal(0 if not shift else 5.0, 1.0, n),
        "b": rng.integers(0, 5, n),
        "c": rng.choice(["x", "y", "z"], n),
    })
    y = 3 * df["a"].values + 2 * df["b"].values + rng.normal(0, 0.5, n)
    return df, y


def _encode(df):
    """Tree models can't take string columns; one-hot the categorical ones."""
    return pd.get_dummies(df, columns=list(df.select_dtypes(exclude="number").columns), dtype=float)


def _toy_regression(*a, **k):
    df, y = _raw_toy_regression(*a, **k)
    return _encode(df), y



def test_stability_risk_regression_normalized():
    """Regression risk must be dimensionless and in [0, 1]."""
    risk = compute_stability_risk(
        scores=[10000, 11000], reference_score=12000, higher_is_better=False
    )
    assert 0 <= risk <= 1


def test_bootstrap_mae_ci():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 1, 200)
    p = y + rng.normal(0, 0.1, 200)
    out = bootstrap_metric_ci(y, p, task="regression", n_bootstrap=50)
    assert out["lower"] <= out["point"] <= out["upper"]
    assert out["lower"] >= 0  # MAE is non-negative


def test_end_to_end_regression():
    X_ref, y_ref = _toy_regression(seed=0)
    X_new, y_new = _toy_regression(seed=1, shift=True)
    model = GradientBoostingRegressor(n_estimators=30, random_state=0)
    model.fit(X_ref, y_ref)
    engine = NEXML(model=model, task="regression",
                   config=NEXMLConfig(task="regression", metric="mae", auto_tune=False))
    engine.fit(X_ref, y_ref)
    report = engine.analyze(
        new_data=X_new, new_target=y_new,
        recent_labeled_data=X_new, recent_labeled_target=y_new,
    )
    assert report.validation_status in {"validated", "rejected"}
    assert report.metadata["task"] == "regression"
    assert report.metadata["primary_metric"] == "mae"
    assert report.metadata["higher_is_better"] is False
    assert "mae" in report.plain_english.lower()


def test_regression_metric_rmse():
    X_ref, y_ref = _toy_regression(seed=0)
    X_new, y_new = _toy_regression(seed=1, shift=True)
    model = GradientBoostingRegressor(n_estimators=20, random_state=0)
    model.fit(X_ref, y_ref)
    engine = NEXML(model=model, task="regression",
                   config=NEXMLConfig(task="regression", metric="rmse", auto_tune=False))
    engine.fit(X_ref, y_ref)
    report = engine.analyze(new_data=X_new, new_target=y_new)
    assert report.metadata["primary_metric"] == "rmse"


def test_recalibrate_skipped_for_regression():
    """Recalibrate should NOT appear in candidate actions for regression."""
    X_ref, y_ref = _toy_regression(seed=0)
    X_new, y_new = _toy_regression(seed=1, shift=True)
    model = GradientBoostingRegressor(n_estimators=20, random_state=0)
    model.fit(X_ref, y_ref)
    engine = NEXML(model=model, task="regression",
                   config=NEXMLConfig(task="regression", auto_tune=False))
    engine.fit(X_ref, y_ref)
    report = engine.analyze(new_data=X_new, new_target=y_new)
    assert "recalibrate" not in report.recommendations
