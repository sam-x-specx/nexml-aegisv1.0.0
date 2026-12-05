"""NEXML v1.0.5 engine.

Changes from v1.0.4:
    - Stability risk computed across validation_chunks (was single-chunk → always 0)
    - report.metadata["lambda_source"] = "tuned" | "default"
    - _chunked_metric_scores() helper for per-chunk stability
"""

from __future__ import annotations

import dataclasses
import time
import warnings

import numpy as np
import pandas as pd

from nexml.core.auto_tuner import tune_lambdas
from nexml.core.configuration import NEXMLConfig
from nexml.core.progress import ProgressReporter
from nexml.detection.data_drift import detect_categorical_drift, detect_numerical_drift
from nexml.detection.concept_drift import detect_label_shift
from nexml.detection.data_quality import detect_quality_issues
from nexml.detection.spectral_drift import detect_spectral_drift
from nexml.diagnosis.bayesian_diagnosis import bayesian_feature_probabilities
from nexml.diagnosis.feature_analysis import rank_features_by_evidence
from nexml.diagnosis.graph_root_cause import graph_root_cause
from nexml.diagnosis.information_ranking import information_ranking
from nexml.diagnosis.root_cause import aggregate_evidence
from nexml.diagnosis.segment_analysis import analyze_segments
from nexml.label_quality.consistency import check_annotation_consistency
from nexml.label_quality.label_error_report import build_label_quality_report
from nexml.label_quality.noise_detector import detect_label_noise
from nexml.math.linear_algebra import (
    eigenvalue_stability,
    pca_reconstruction_error,
    svd_dimensionality_score,
)
from nexml.recovery.intervention import apply_intervention
from nexml.recovery.recommendations import generate_candidate_actions
from nexml.reporting.plain_english import build_plain_english
from nexml.reporting.reports import build_report
from nexml.validation.comparison import compare_candidates
from nexml.validation.conformal import bootstrap_metric_ci, paired_gain_ci
from nexml.validation.performance import compute_metrics
from nexml.validation.stability import compute_paired_stability_risk


class NEXML:
    """Model-agnostic ML failure diagnosis and validated recovery."""

    def __init__(self, model, task: str = "classification", config: NEXMLConfig | None = None):
        if task not in ("classification", "regression"):
            raise ValueError(f"task must be 'classification' or 'regression', got {task!r}")
        self.model = model
        self.task = task
        # Work on a copy so analyze()/auto-tune never mutate the caller's config.
        self.config = dataclasses.replace(config, task=task) if config else NEXMLConfig(task=task)
        self._reference_X: pd.DataFrame | None = None
        self._reference_y: np.ndarray | None = None
        self._feature_importance: pd.Series | None = None
        self._holdout_X: pd.DataFrame | None = None
        self._holdout_y: np.ndarray | None = None

    def fit(
        self,
        reference_data: pd.DataFrame,
        reference_target: np.ndarray,
        reference_holdout_data: pd.DataFrame | None = None,
        reference_holdout_target: np.ndarray | None = None,
    ):
        """Register the reference (training-time) data.

        Pass ``reference_holdout_*`` (reference rows the model was NOT trained
        on) to get an honest "performance before drift" number. Without it the
        report does not state a reference score, because scoring a model on its
        own training data is not a meaningful baseline.
        """
        self._reference_X = reference_data.copy()
        self._reference_y = np.asarray(reference_target)
        self._holdout_X = (
            reference_holdout_data.copy() if reference_holdout_data is not None else None
        )
        self._holdout_y = (
            np.asarray(reference_holdout_target) if reference_holdout_target is not None else None
        )
        self._feature_importance = self._compute_importance(reference_data)
        return self

    def analyze(
        self,
        new_data: pd.DataFrame,
        new_target: np.ndarray | None = None,
        recent_labeled_data: pd.DataFrame | None = None,
        recent_labeled_target: np.ndarray | None = None,
        validation_data: pd.DataFrame | None = None,
        validation_target: np.ndarray | None = None,
        candidate_actions: list[str] | None = None,
        progress: bool | None = None,
    ):
        if self._reference_X is None:
            raise RuntimeError("Call fit() before analyze().")
        cfg = dataclasses.replace(self.config)  # local copy: tuning must not leak across calls
        higher_better = cfg.higher_is_better()
        metric_name = cfg.resolved_metric()
        stage_errors: list[str] = []

        def _record(stage: str, exc: Exception) -> None:
            msg = f"{stage}: {type(exc).__name__}: {exc}"
            stage_errors.append(msg)
            warnings.warn(f"NEXML stage failed - {msg}", RuntimeWarning, stacklevel=3)

        reporter = ProgressReporter(enabled=progress)
        reporter.start()

        # ─── 1. DETECTION ────────────────────────────────────────────────
        reporter.stage("Detection", "drift, quality, spectral", 10)
        num_drift = detect_numerical_drift(self._reference_X, new_data, alpha=cfg.drift_alpha)
        cat_drift = detect_categorical_drift(self._reference_X, new_data, alpha=cfg.drift_alpha)
        quality = detect_quality_issues(self._reference_X, new_data)
        drift_table = pd.concat([num_drift, cat_drift], ignore_index=True)
        if not drift_table.empty:
            drift_table = drift_table[
                drift_table["statistic"] >= cfg.effect_size_threshold
            ].reset_index(drop=True)

        reporter.stage("Detection", "multivariate (PCA/SVD/eigen)", 20)
        multivariate = {}
        try:
            multivariate["pca_reconstruction_error"] = pca_reconstruction_error(
                self._reference_X, new_data
            )
            multivariate["svd_dimensionality_score"] = svd_dimensionality_score(
                self._reference_X, new_data
            )
            multivariate["eigenvalue_stability"] = eigenvalue_stability(
                self._reference_X, new_data
            )
        except Exception as exc:  # noqa: BLE001
            _record("multivariate drift", exc)

        spectral = {}
        if cfg.spectral_drift:
            for col in self._reference_X.select_dtypes(include="number").columns:
                try:
                    sig = detect_spectral_drift(
                        self._reference_X[col].values, new_data[col].values
                    )
                    if sig.get("drift_detected"):
                        spectral[col] = sig
                except Exception as exc:  # noqa: BLE001
                    _record(f"spectral drift [{col}]", exc)

        # ─── 2. DIAGNOSIS ────────────────────────────────────────────────
        reporter.stage("Diagnosis", "bayesian, information, pagerank", 30)
        drift_scores = (
            {row["feature"]: row["statistic"] for _, row in drift_table.iterrows()}
            if not drift_table.empty
            else {}
        )
        bayes_table = pd.DataFrame()
        if cfg.bayesian_diagnosis and not drift_table.empty:
            bayes_table = bayesian_feature_probabilities(drift_table)
            prob_map = dict(zip(bayes_table["feature"], bayes_table["cause_probability"]))
            drift_table["cause_probability"] = drift_table["feature"].map(prob_map).fillna(0.0)

        info_table = pd.DataFrame()
        if cfg.information_ranking:
            try:
                info_table = information_ranking(
                    self._reference_X, new_data, self._reference_y, task=self.task
                )
            except Exception as exc:  # noqa: BLE001
                _record("information ranking", exc)

        graph_table = pd.DataFrame()
        if cfg.graph_root_cause and drift_scores:
            try:
                graph_table = graph_root_cause(self._reference_X, new_data, drift_scores)
            except Exception as exc:  # noqa: BLE001
                _record("graph root cause", exc)

        feature_evidence = rank_features_by_evidence(
            drift_table, self._feature_importance, cfg
        )

        reporter.stage("Diagnosis", "segment analysis", 40)
        segment_table = pd.DataFrame()
        if new_target is not None:
            try:
                segment_table = analyze_segments(
                    self._reference_X,
                    new_data,
                    self._reference_y,
                    self.model.predict(self._reference_X),
                    np.asarray(new_target),
                    self.model.predict(new_data),
                    task=self.task,
                )
            except Exception as exc:  # noqa: BLE001
                _record("segment analysis", exc)

        # ─── 2b. LABEL QUALITY ───────────────────────────────────────────
        reporter.stage("Label quality", "noise + consistency", 55)
        label_quality_report = {}
        if cfg.label_quality and new_target is not None:
            try:
                noise_table = detect_label_noise(
                    self.model, new_data, np.asarray(new_target), task=self.task
                )
                consistency = check_annotation_consistency(
                    self._reference_X, self._reference_y, task=self.task
                )
                label_quality_report = build_label_quality_report(noise_table, consistency)
            except Exception as exc:  # noqa: BLE001
                _record("label quality", exc)

        # Label (prior) shift: did the target distribution itself change?
        label_shift = {}
        if new_target is not None:
            try:
                label_shift = detect_label_shift(self._reference_y, np.asarray(new_target), task=self.task)
            except Exception as exc:  # noqa: BLE001
                _record("label shift", exc)

        diagnosis = aggregate_evidence(feature_evidence, segment_table, quality)
        diagnosis["bayesian_cause_probabilities"] = (
            bayes_table[["feature", "cause_probability"]].to_dict("records")
            if not bayes_table.empty
            else []
        )
        diagnosis["information_ranking"] = (
            info_table.head(5).to_dict("records") if not info_table.empty else []
        )
        diagnosis["graph_pagerank"] = (
            graph_table.head(5).to_dict("records") if not graph_table.empty else []
        )
        diagnosis["multivariate_drift"] = multivariate
        diagnosis["spectral_drift"] = spectral
        diagnosis["label_quality"] = label_quality_report
        diagnosis["label_shift"] = label_shift
        diagnosis["stage_errors"] = stage_errors

        # ─── 3. RECOVERY ─────────────────────────────────────────────────
        reporter.stage("Recovery", "generating candidate actions", 70)
        if candidate_actions is None:
            candidate_actions = generate_candidate_actions(diagnosis, task=self.task)

        # ─── 4. VALIDATION ───────────────────────────────────────────────
        retrain_X = recent_labeled_data if recent_labeled_data is not None else None
        retrain_y = recent_labeled_target if recent_labeled_target is not None else None

        if validation_data is not None and validation_target is not None:
            val_X, val_y = validation_data, np.asarray(validation_target)
        elif recent_labeled_data is not None and recent_labeled_target is not None:
            warnings.warn(
                "No validation_data provided; using recent_labeled_data as both "
                "retraining and validation window. This WILL cause train-on-test "
                "leakage. Pass validation_data / validation_target for honest results.",
                UserWarning,
            )
            val_X, val_y = recent_labeled_data, np.asarray(recent_labeled_target)
        else:
            val_X = new_data
            val_y = np.asarray(new_target) if new_target is not None else None

        if retrain_X is not None and val_X is not None:
            self._warn_if_recent_is_reference(retrain_X, reporter)

        baseline_metric = float("nan")
        baseline_ci = {}
        baseline_on_reference = float("nan")
        if val_y is not None:
            base_pred = self.model.predict(val_X)
            base_scores = compute_metrics(np.asarray(val_y), base_pred, task=self.task)
            baseline_metric = base_scores.get(cfg.resolved_metric(), float("nan"))
            if cfg.conformal_bounds:
                baseline_ci = bootstrap_metric_ci(
                    np.asarray(val_y), base_pred, task=self.task, alpha=cfg.drift_alpha,
                    metric=metric_name,
                )
        # Honest "before drift" score: only from rows the model was not trained on.
        baseline_on_training = float("nan")
        if self._holdout_X is not None and self._holdout_y is not None:
            try:
                h_pred = self.model.predict(self._holdout_X)
                h_scores = compute_metrics(self._holdout_y, h_pred, task=self.task)
                baseline_on_reference = h_scores.get(metric_name, float("nan"))
            except Exception as exc:  # noqa: BLE001
                _record("held-out reference scoring", exc)
        if self._reference_y is not None:
            try:
                t_pred = self.model.predict(self._reference_X)
                t_scores = compute_metrics(self._reference_y, t_pred, task=self.task)
                baseline_on_training = t_scores.get(metric_name, float("nan"))
            except Exception as exc:  # noqa: BLE001
                _record("training-set scoring", exc)

        # Bounded scores (F1, accuracy, R2...) are already comparable across tasks;
        # error metrics (MAE/RMSE) are scaled by the baseline error.
        _bounded = metric_name in ("f1", "accuracy", "precision", "recall", "roc_auc", "r2")
        gain_scale = 1.0 if (_bounded or not baseline_metric == baseline_metric) else max(abs(baseline_metric), 1e-9)

        validation_records = []
        if val_y is not None:
            total_actions = len(candidate_actions)
            for idx, action in enumerate(candidate_actions, start=1):
                reporter.action(action, idx, total_actions, label="Validation")
                t0 = time.time()
                try:
                    train_X = retrain_X if retrain_X is not None else val_X
                    train_y = retrain_y if retrain_y is not None else np.asarray(val_y)
                    new_model, desc = apply_intervention(
                        action,
                        self.model,
                        self._reference_X,
                        self._reference_y,
                        train_X,
                        train_y,
                        task=self.task,
                    )
                    pred = new_model.predict(val_X)
                    scores = compute_metrics(np.asarray(val_y), pred, task=self.task)
                    metric_value = float(scores.get(cfg.resolved_metric(), float("nan")))
                    ci = (
                        bootstrap_metric_ci(
                            np.asarray(val_y), pred, task=self.task, alpha=cfg.drift_alpha,
                            metric=metric_name,
                        )
                        if cfg.conformal_bounds
                        else {}
                    )
                    gain_ci = (
                        paired_gain_ci(
                            np.asarray(val_y), base_pred, pred, task=self.task,
                            metric=metric_name, higher_is_better=higher_better,
                            alpha=cfg.drift_alpha,
                        )
                        if cfg.conformal_bounds
                        else {}
                    )
                    # Paired stability: candidate vs baseline on the SAME chunks.
                    cand_chunks = self._chunked_metric_scores(
                        np.asarray(val_y), pred, task=self.task,
                        n_chunks=cfg.validation_chunks,
                    )
                    base_chunks = self._chunked_metric_scores(
                        np.asarray(val_y), base_pred, task=self.task,
                        n_chunks=cfg.validation_chunks,
                    )
                    sign = 1.0 if higher_better else -1.0
                    chunk_gains = [
                        sign * (c - b) for c, b in zip(cand_chunks, base_chunks)
                    ]
                    risk = compute_paired_stability_risk(chunk_gains, scale=gain_scale)
                    validation_records.append(
                        {
                            "action": action,
                            "description": desc,
                            "metric": metric_value,
                            "metric_ci_lower": ci.get("lower", metric_value),
                            "metric_ci_upper": ci.get("upper", metric_value),
                            "gain_ci_lower": gain_ci.get("lower"),
                            "gain_ci_upper": gain_ci.get("upper"),
                            "baseline_metric": baseline_metric,
                            "cost_seconds": time.time() - t0,
                            "risk": risk,
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    _record(f"validation [{action}]", exc)
                    validation_records.append(
                        {
                            "action": action,
                            "description": f"Failed: {exc}",
                            "metric": float("nan"),
                            "metric_ci_lower": float("nan"),
                            "metric_ci_upper": float("nan"),
                            "baseline_metric": baseline_metric,
                            "cost_seconds": time.time() - t0,
                            "risk": 1.0,
                        }
                    )

        # ─── AUTO-TUNE + lambda_source ───────────────────────────────────
        lambda_source = "default"
        if cfg.auto_tune and len(validation_records) >= 2:
            tuned = tune_lambdas(validation_records, higher_is_better=higher_better, gain_scale=gain_scale)
            cfg.cost_lambda = tuned["lambda_cost"]
            cfg.risk_lambda = tuned["lambda_risk"]
            lambda_source = tuned.get("lambda_source", "default")

        if validation_records:
            ranked = compare_candidates(
                validation_records, cfg, higher_is_better=higher_better, gain_scale=gain_scale
            )
            validation_list = ranked.to_dict(orient="records")
        else:
            validation_list = []

        # ─── 5. REPORTING ────────────────────────────────────────────────
        reporter.stage("Reporting", "building L1/L2/L3", 95)
        report = build_report(diagnosis, candidate_actions, validation_list)
        report.metadata = {
            "task": self.task,
            "baseline_metric": baseline_metric,
            "baseline_ci": baseline_ci,
            "baseline_on_reference": baseline_on_reference,
            "baseline_on_training": baseline_on_training,
            "stage_errors": stage_errors,
            "primary_metric": cfg.resolved_metric(),
            "higher_is_better": higher_better,
            "n_reference": len(self._reference_X),
            "n_new": len(new_data),
            "n_retrain": len(retrain_X) if retrain_X is not None else None,
            "n_validation": len(val_X),
            "validation_is_independent": bool(
                validation_data is not None
                or (retrain_X is None and recent_labeled_data is None)
            ),
            "lambda_cost": cfg.cost_lambda,
            "lambda_risk": cfg.risk_lambda,
            "lambda_source": lambda_source,
            "validation_chunks": cfg.validation_chunks,
        }
        report.plain_english = build_plain_english(report)
        reporter.stage("Finished", "all stages complete", 100)
        reporter.done()
        return report

    def _chunked_metric_scores(
        self, y_true: np.ndarray, y_pred: np.ndarray, task: str, n_chunks: int = 5
    ) -> list[float]:
        """Split validation into n_chunks contiguous slices and compute the
        primary metric on each. Used for stability risk — a single chunk always
        gives variance = 0, making λ_risk useless.
        """
        n = len(y_true)
        if n < n_chunks * 5:
            scores = compute_metrics(y_true, y_pred, task=task)
            return [float(scores.get(self.config.resolved_metric(), float("nan")))]
        chunk_size = n // n_chunks
        out: list[float] = []
        for i in range(n_chunks):
            start = i * chunk_size
            end = (i + 1) * chunk_size if i < n_chunks - 1 else n
            chunk_scores = compute_metrics(
                y_true[start:end], y_pred[start:end], task=task
            )
            out.append(
                float(chunk_scores.get(self.config.resolved_metric(), float("nan")))
            )
        return out

    def _warn_if_recent_is_reference(
        self, recent_X: pd.DataFrame, reporter: ProgressReporter
    ) -> None:
        try:
            num_cols = self._reference_X.select_dtypes(include="number").columns
            if len(num_cols) == 0:
                return
            ref_means = self._reference_X[num_cols].mean()
            rec_means = recent_X[num_cols].mean()
            ref_std = self._reference_X[num_cols].std().replace(0, 1e-9)
            z_scores = ((rec_means - ref_means) / ref_std).abs()
            max_z = float(z_scores.max()) if len(z_scores) else 0.0
            if max_z < 0.3:
                reporter.warn(
                    f"recent_labeled_data looks statistically identical to reference "
                    f"(max |z| = {max_z:.2f}). Retraining interventions will not help. "
                    f"Pass LABELS FROM THE NEW PRODUCTION DISTRIBUTION as recent_labeled_data."
                )
        except Exception:
            pass

    def _compute_importance(self, X: pd.DataFrame) -> pd.Series | None:
        if hasattr(self.model, "feature_importances_"):
            try:
                imp = self.model.feature_importances_
                if len(imp) == X.shape[1]:
                    return pd.Series(imp, index=X.columns)
            except Exception:
                pass
        if hasattr(self.model, "coef_"):
            try:
                coef = np.abs(np.ravel(self.model.coef_))
                if len(coef) == X.shape[1]:
                    return pd.Series(coef, index=X.columns)
            except Exception:
                pass
        return None
