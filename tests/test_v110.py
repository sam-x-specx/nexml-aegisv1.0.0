"""Tests for v1.1.0 fixes."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from nexml import NEXML, NEXMLConfig
from nexml.detection.concept_drift import detect_label_shift
from nexml.label_quality.noise_detector import detect_label_noise
from nexml.validation.comparison import compare_candidates
from nexml.validation.conformal import paired_gain_ci
from nexml.validation.performance import compute_metrics


def test_binary_f1_scores_positive_class():
    y = np.array([0] * 95 + [1] * 5)
    pred = np.zeros(100, dtype=int)  # never predicts the rare class
    assert compute_metrics(y, pred)["f1"] == 0.0  # weighted F1 would be ~0.93


def test_multiclass_and_odd_labels_use_weighted():
    assert compute_metrics(np.array([-1, 1, -1, 1]), np.array([-1, 1, 1, 1]))["f1"] > 0
    assert compute_metrics(np.array(["a", "b", "a"]), np.array(["a", "b", "b"]))["f1"] > 0


def test_regression_metrics_untouched():
    out = compute_metrics(np.array([1.0, 2, 3]), np.array([1.0, 2, 4]), task="regression")
    assert set(out) == {"mae", "rmse", "r2"}


def test_paired_gain_ci_direction():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good, bad = y.copy(), 1 - y
    assert paired_gain_ci(y, bad, good)["lower"] > 0
    assert paired_gain_ci(y, good, bad)["upper"] < 0
    yr = rng.normal(0, 1, 400)  # regression, lower MAE is better
    gain = paired_gain_ci(yr, yr + 1.0, yr + 0.1, task="regression", metric="mae", higher_is_better=False)
    assert gain["lower"] > 0


def test_gain_ci_crossing_zero_blocks_acceptance():
    cfg = NEXMLConfig()
    base = {"action": "a", "description": "", "metric": 0.8, "baseline_metric": 0.7,
            "cost_seconds": 0.0, "risk": 0.0}
    ok = compare_candidates([{**base, "gain_ci_lower": 0.02, "gain_ci_upper": 0.2}], cfg)
    no = compare_candidates([{**base, "gain_ci_lower": -0.01, "gain_ci_upper": 0.2}], cfg)
    assert bool(ok["acceptable"][0]) and not bool(no["acceptable"][0])


def test_label_shift_detection():
    rng = np.random.default_rng(0)
    ref = (rng.random(2000) < 0.02).astype(int)
    new = (rng.random(2000) < 0.20).astype(int)
    assert detect_label_shift(ref, new)["shift_detected"]
    assert not detect_label_shift(ref, (rng.random(2000) < 0.02).astype(int))["shift_detected"]
    r = detect_label_shift(rng.normal(0, 1, 500), rng.normal(2, 1, 500), task="regression")
    assert r["shift_detected"]


def test_noise_detector_flags_confident_disagreements():
    rng = np.random.default_rng(0)
    n = 600
    X = pd.DataFrame({"a": rng.normal(0, 1, n), "b": rng.normal(0, 1, n)})
    y = (X["a"] > 0).astype(int).values.copy()
    flipped = rng.choice(n, 60, replace=False)
    y[flipped] = 1 - y[flipped]
    out = detect_label_noise(RandomForestClassifier(n_estimators=30, random_state=0), X, y)
    sus = out[out["suspect"]]
    assert (sus["confidence"] >= 0.7).all()
    assert len(set(sus["index"]) & set(flipped)) / max(len(sus), 1) > 0.8


def test_user_config_is_not_mutated():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(0, 1, 400), "b": rng.normal(0, 1, 400)})
    y = (X["a"] > 0).astype(int).values
    Xn = X.copy()
    Xn["a"] += 2
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X, y)
    cfg = NEXMLConfig(auto_tune=True)
    before = (cfg.cost_lambda, cfg.risk_lambda, cfg.task)
    eng = NEXML(model, task="classification", config=cfg)
    eng.fit(X, y)
    eng.analyze(Xn, y, recent_labeled_data=Xn, recent_labeled_target=y,
                validation_data=Xn, validation_target=y)
    assert (cfg.cost_lambda, cfg.risk_lambda, cfg.task) == before


def test_reference_score_only_from_holdout():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(0, 1, 600), "b": rng.normal(0, 1, 600)})
    y = ((X["a"] + rng.normal(0, 1, 600)) > 0).astype(int).values
    model = RandomForestClassifier(n_estimators=20, random_state=0).fit(X.iloc[:400], y[:400])
    Xn = X.iloc[400:].reset_index(drop=True)
    eng = NEXML(model, task="classification", config=NEXMLConfig(auto_tune=False))
    eng.fit(X.iloc[:400], y[:400])
    rep = eng.analyze(Xn, y[400:], validation_data=Xn, validation_target=y[400:])
    assert rep.metadata["baseline_on_reference"] != rep.metadata["baseline_on_reference"]  # NaN
    eng.fit(X.iloc[:400], y[:400], reference_holdout_data=Xn, reference_holdout_target=y[400:])
    rep = eng.analyze(Xn, y[400:], validation_data=Xn, validation_target=y[400:])
    assert rep.metadata["baseline_on_reference"] < 0.95  # honest, not the ~1.0 train score


def test_bounded_metric_risk_not_inflated_by_tiny_baseline():
    """F1 baseline of 0.02 must not blow risk up 50x (scale=1 for bounded scores)."""
    from nexml.validation.stability import compute_paired_stability_risk
    gains = [0.14, 0.17, 0.12, 0.18, 0.15]
    assert compute_paired_stability_risk(gains, scale=1.0) < 0.1


def test_paired_risk_penalises_chunks_worse_than_baseline():
    from nexml.validation.stability import compute_paired_stability_risk
    steady = compute_paired_stability_risk([0.1, 0.1, 0.1, 0.1], scale=1.0)
    risky = compute_paired_stability_risk([0.3, 0.3, -0.2, 0.3], scale=1.0)
    assert risky > steady


def test_comparison_gain_scale_for_error_metrics():
    cfg = NEXMLConfig(min_performance_gain=0.01)
    r = {"action": "a", "description": "", "metric": 90.0, "baseline_metric": 100.0,
         "cost_seconds": 0.0, "risk": 0.0, "gain_ci_lower": 5.0, "gain_ci_upper": 15.0}
    out = compare_candidates([r], cfg, higher_is_better=False, gain_scale=100.0)
    assert abs(out["J"][0] - 0.10) < 1e-9 and bool(out["acceptable"][0])


def test_regression_noise_detector_does_not_flag_fixed_fraction():
    rng = np.random.default_rng(0)
    from sklearn.ensemble import RandomForestRegressor
    X = pd.DataFrame({"a": rng.normal(0, 1, 400), "b": rng.normal(0, 1, 400)})
    y = 3 * X["a"].values + rng.normal(0, 0.1, 400)
    out = detect_label_noise(RandomForestRegressor(n_estimators=30, random_state=0), X, y, task="regression")
    assert out["suspect"].mean() < 0.1  # clean labels: far fewer than the old fixed 30%
