"""Tests specifically for v1.0.2 fixes."""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from nexml import NEXML, NEXMLConfig
from nexml.core.auto_tuner import tune_lambdas
from nexml.math.linear_algebra import eigenvalue_stability, pca_reconstruction_error


def _toy(n=500, seed=0, shift=False):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "a": rng.normal(0 if not shift else 2.0, 1.0, n),
        "b": rng.integers(0, 5, n),
    })
    y = (df["a"] + rng.normal(0, 0.5, n) > 0).astype(int)
    return df, y


def test_pca_reconstruction_error_nonzero_on_shifted_data():
    """v1.0.2 fix: PCA must drop at least one component, so error > 0."""
    X_ref, _ = _toy(seed=0)
    X_new, _ = _toy(seed=1, shift=True)
    err = pca_reconstruction_error(X_ref, X_new)
    assert err > 0.01, f"Expected non-trivial reconstruction error, got {err}"


def test_eigenvalue_stability_bounded():
    """v1.0.2 fix: eigenvalue stability must be in [0, 2]."""
    X_ref, _ = _toy(seed=0)
    X_new, _ = _toy(seed=1, shift=True)
    val = eigenvalue_stability(X_ref, X_new)
    assert 0.0 <= val <= 2.0, f"Expected bounded value, got {val}"


def test_auto_tuner_avoids_degenerate_zero_lambdas():
    """v1.0.2 fix: auto-tuner should not pick λ = (0, 0)."""
    # Three actions: one clear winner, two losers
    results = [
        {"metric": 0.95, "baseline_metric": 0.85, "cost_seconds": 1.0, "risk": 0.01},
        {"metric": 0.86, "baseline_metric": 0.85, "cost_seconds": 1.0, "risk": 0.01},
        {"metric": 0.855, "baseline_metric": 0.85, "cost_seconds": 1.0, "risk": 0.01},
    ]
    tuned = tune_lambdas(results, higher_is_better=True)
    # At least one λ should be positive so losers are filtered out
    assert tuned["lambda_cost"] > 0 or tuned["lambda_risk"] > 0, (
        f"Degenerate λ = 0 selected: {tuned}"
    )


def test_independent_validation_no_perfect_scores():
    """v1.0.2 fix: with a truly held-out validation set, no action should
    achieve a perfect metric when label noise is present."""
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({
        "a": rng.normal(0, 1, n),
        "b": rng.normal(0, 1, n),
    })
    y = (X["a"] + rng.normal(0, 0.5, n) > 0).astype(int).values.copy()
    # Inject noise
    noise_idx = rng.choice(n, size=int(0.10 * n), replace=False)
    y[noise_idx] = 1 - y[noise_idx]

    X_train, X_recent, X_val = X.iloc[:300], X.iloc[300:450], X.iloc[450:]
    y_train, y_recent, y_val = y[:300], y[300:450], y[450:]

    model = RandomForestClassifier(n_estimators=30, random_state=0)
    model.fit(X_train, y_train)

    engine = NEXML(model=model, task="classification",
                   config=NEXMLConfig(task="classification", auto_tune=False))
    engine.fit(reference_data=X_train, reference_target=y_train)
    report = engine.analyze(
        new_data=X_val, new_target=y_val,
        recent_labeled_data=X_recent, recent_labeled_target=y_recent,
        validation_data=X_val, validation_target=y_val,
    )
    # No action should hit perfect F1 when 10% noise is present
    for v in report.validation:
        assert v["metric"] < 0.999, (
            f"Action {v['action']} hit {v['metric']} — likely train-on-test leakage"
        )


def test_validation_is_independent_flag():
    """v1.0.2 fix: metadata flag tells the user whether validation was honest."""
    X_ref, y_ref = _toy(seed=0)
    X_new, y_new = _toy(seed=1, shift=True)

    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(X_ref, y_ref)

    engine = NEXML(model=model, task="classification",
                   config=NEXMLConfig(task="classification", auto_tune=False))
    engine.fit(X_ref, y_ref)

    # Case A: explicit validation_data → independent
    report_a = engine.analyze(
        new_data=X_new, new_target=y_new,
        recent_labeled_data=X_ref, recent_labeled_target=y_ref,
        validation_data=X_new, validation_target=y_new,
    )
    assert report_a.metadata["validation_is_independent"] is True

    # Case B: no validation_data, only recent → leaky
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report_b = engine.analyze(
            new_data=X_new, new_target=y_new,
            recent_labeled_data=X_ref, recent_labeled_target=y_ref,
        )
    assert report_b.metadata["validation_is_independent"] is False
