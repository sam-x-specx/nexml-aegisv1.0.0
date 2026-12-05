"""Classification tests for NEXML."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from nexml import NEXML, NEXMLConfig
from nexml.detection.spectral_drift import detect_spectral_drift
from nexml.diagnosis.bayesian_diagnosis import bayesian_feature_probabilities
from nexml.diagnosis.graph_root_cause import graph_root_cause
from nexml.label_quality.noise_detector import detect_label_noise
from nexml.math.calculus import cumulative_error_integral, numerical_derivative
from nexml.math.linear_algebra import pca_reconstruction_error, spectral_entropy
from nexml.validation.conformal import bootstrap_metric_ci


def _raw_toy_data(seed=0, shift=False, n=400):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "a": rng.normal(0 if not shift else 2.0, 1.0, n),
        "b": rng.integers(0, 5, n),
        "c": rng.choice(["x", "y", "z"], n),
    })
    y = (df["a"] + df["b"] * 0.3 + rng.normal(0, 0.5, n) > 1.0).astype(int)
    return df, y


def _encode(df):
    """Tree models can't take string columns; one-hot the categorical ones."""
    return pd.get_dummies(df, columns=list(df.select_dtypes(exclude="number").columns), dtype=float)


def _toy_data(*a, **k):
    df, y = _raw_toy_data(*a, **k)
    return _encode(df), y



def test_spectral_drift_detects_periodic_change():
    t = np.linspace(0, 20, 400)
    ref = np.sin(2 * np.pi * t) + np.random.normal(0, 0.1, 400)
    cur = np.sin(2 * np.pi * 3 * t) + np.random.normal(0, 0.1, 400)
    out = detect_spectral_drift(ref, cur)
    assert out["drift_detected"] is True
    assert out["dominant_frequency_shift"] != 0


def test_bayesian_probabilities_sum_to_one():
    df = pd.DataFrame({"feature": ["x", "y", "z"], "statistic": [0.8, 0.2, 0.5]})
    out = bayesian_feature_probabilities(df)
    assert abs(out["cause_probability"].sum() - 1.0) < 0.01


def test_graph_root_cause_pagerank():
    rng = np.random.default_rng(0)
    n = 300
    a = rng.normal(0, 1, n)
    b = a * 0.9 + rng.normal(0, 0.1, n)
    ref = pd.DataFrame({"a": a, "b": b})
    cur = pd.DataFrame({"a": a + 3, "b": b + 3})
    out = graph_root_cause(ref, cur, {"a": 0.8, "b": 0.2})
    assert not out.empty
    assert out["feature"].iloc[0] == "a"


def test_calculus_derivative_and_integral():
    y = np.array([0, 1, 2, 3, 4], dtype=float)
    d = numerical_derivative(y)
    assert np.allclose(d, np.ones_like(y))
    out = cumulative_error_integral(y)
    assert out["integral"] > 0


def test_pca_reconstruction_error_zero_when_identical():
    df = pd.DataFrame({"a": np.random.randn(100), "b": np.random.randn(100)})
    err = pca_reconstruction_error(df, df.copy())
    assert err < 1e-6


def test_conformal_bootstrap():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.integers(0, 2, 200)
    out = bootstrap_metric_ci(y, p, n_bootstrap=50)
    assert out["lower"] <= out["point"] <= out["upper"]


def test_label_noise_detection():
    rng = np.random.default_rng(0)
    n = 300
    X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y = (X["a"] + rng.normal(0, 0.3, n) > 0).astype(int).values.copy()
    noise_idx = rng.choice(n, size=30, replace=False)
    y[noise_idx] = 1 - y[noise_idx]
    model = RandomForestClassifier(n_estimators=20, random_state=0)
    model.fit(X, y)
    out = detect_label_noise(model, X, y, task="classification")
    assert out["suspect"].sum() > 0


def test_end_to_end_classification():
    X_ref, y_ref = _toy_data(seed=0)
    X_new, y_new = _toy_data(seed=1, shift=True)
    model = RandomForestClassifier(n_estimators=30, random_state=0)
    model.fit(X_ref, y_ref)
    engine = NEXML(model=model, task="classification",
                   config=NEXMLConfig(task="classification", auto_tune=False))
    engine.fit(X_ref, y_ref)
    report = engine.analyze(
        new_data=X_new, new_target=y_new,
        recent_labeled_data=X_new, recent_labeled_target=y_new,
    )
    assert report.validation_status in {"validated", "rejected"}
    assert report.plain_english.startswith("PLAIN ENGLISH SUMMARY")
    assert "EXPERT DIAGNOSTICS" in report.expert_diagnostics()
    assert "label_quality" in report.diagnosis
    assert report.metadata["task"] == "classification"


def test_spectral_entropy_bounds():
    h = spectral_entropy(np.random.randn(100))
    assert 0 <= h <= np.log2(51)
