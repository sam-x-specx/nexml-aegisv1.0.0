# Changelog

## [1.1.0] - 2026-12-05

### Fixed
- **Binary F1**: binary 0/1 tasks now score the positive class. Weighted F1 hid total failure on imbalanced data (fraud: 0.72 reported vs 0.02 real). Multiclass and non-0/1 labels still use weighted. Regression metrics unchanged.
- **Reference score**: no longer computed on training data. Pass `reference_holdout_data/target` to `fit()`; otherwise no reference score or "performance dropped" warning is shown.
- **Gain confidence interval**: validation now bootstraps the *paired improvement* over the baseline. A candidate is acceptable only if the gain CI excludes zero. Reports show "gain +x (95% CI ...)" instead of the CI of the metric.
- **Regression CI metric**: bootstrap CIs use the configured metric (previously always MAE, even for rmse/r2).
- **Label noise detector**: threshold logic was inverted (flagged disagreements where the model was *unsure*). Now flags confident disagreements.
- **label_cleanup**: drops rows via out-of-fold label-noise detection, not the stale model's confidence.
- **Stability risk**: now *paired* (candidate vs baseline on the same validation chunks) and scaled sensibly: by 1.0 for bounded scores (F1, accuracy, R2) and by the baseline error for MAE/RMSE. Previously it used variance (squared units) and divided by the baseline even when that was ~0 (F1 0.02).
- **Regression ranking**: J and `min_performance_gain` now use gain relative to the baseline error, so raw MAE units no longer swamp the risk and cost terms.
- **Regression label-noise detector**: uses a robust outlier rule (median + 3.5 MAD) instead of always flagging the top 30% of residuals.
- **PCA reconstruction error**: reported as excess over the reference's own error (was non-zero for identical data).
- **Swallowed errors**: failing stages now emit a `RuntimeWarning` and are listed in `report.metadata["stage_errors"]`, L1 and L3.
- **Config mutation**: `NEXML` and `analyze()` work on copies; auto-tune no longer changes the caller's config.
- **Cause probability wording**: reported as share of measured drift evidence (not a causal probability).
- `roc_auc` is computed only when `y_score` is supplied (was always NaN from hard labels).

### Added
- `detect_label_shift` (target/prior shift) in the diagnosis, L1, L2 and L3 reports.
- `paired_gain_ci`, `metric_fn`.
- `tests/test_v110.py`.

### Changed
- `spectral_drift` is now off by default; FFT drift is only meaningful for time-ordered data.
- Removed large commented-out legacy code from core modules.
- Fixed tests that fed string columns to tree models or mutated read-only arrays.

### Not addressed
- Concept drift (P(y|x) changing while P(y) is stable) is not detected separately.

## [1.0.1] — 2025-12-04 — "Aegis-r"

### Fixed
- **Regression CI display**: `plain_english` now correctly reports "reduced mae" for regression (was "improved mae" with flipped CI sign).
- **Stability risk normalization**: `compute_stability_risk` now normalizes by `|reference|`, making `risk < 0.5` reachable for regression tasks.
- **Report metadata**: `report.metadata["task"]` is now populated.

### Added
- Full regression support: `task="regression"` works end-to-end.
- `examples/house_price_regression_demo.py`
- `tests/test_regression.py`
- `nexml/__main__.py` CLI banner.

## [1.0.0] — 2025-12-04 — "Aegis"

First stable release. Frozen API. Classification support complete.
