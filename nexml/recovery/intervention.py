"""Apply a candidate corrective action to produce a new model/pipeline.

v1.0.3 changes:
    - `label_cleanup` now actually drops high-residual / low-confidence rows
      before retraining, making it a distinct intervention.
    - `segment_specific_handling` trains ONE model per categorical segment
      instead of falling back to the combined retrain.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV

from nexml.label_quality.noise_detector import detect_label_noise


def apply_intervention(
    action: str,
    model,
    reference_X: pd.DataFrame,
    reference_y: np.ndarray,
    recent_X: pd.DataFrame,
    recent_y: np.ndarray,
    task: str = "classification",
):
    if action == "recalibrate" and task == "classification":
        calibrated = CalibratedClassifierCV(clone(model), method="isotonic", cv=3)
        calibrated.fit(reference_X, reference_y)
        return calibrated, "Isotonic recalibration on reference data."

    if action == "retrain_recent":
        new_model = clone(model)
        new_model.fit(recent_X, recent_y)
        return new_model, "Retrained on most recent labeled window."

    if action == "impute_adjust":
        new_model = clone(model)
        ref, rec = reference_X.copy(), recent_X.copy()
        for col in ref.columns:
            if ref[col].isna().any() or rec[col].isna().any():
                if ref[col].dtype.kind in "biufc":
                    fill = ref[col].median()
                else:
                    fill = ref[col].mode().iloc[0] if not ref[col].mode().empty else "__NA__"
                ref[col] = ref[col].fillna(fill)
                rec[col] = rec[col].fillna(fill)
        combined_X = pd.concat([ref, rec], ignore_index=True)
        combined_y = np.concatenate([reference_y, recent_y])
        new_model.fit(combined_X, combined_y)
        return new_model, "Retrained with median/mode imputation."

    if action == "encoding_revision":
        new_model = clone(model)
        ref, rec = reference_X.copy(), recent_X.copy()
        for col in ref.select_dtypes(include=["object", "category"]).columns:
            known = set(ref[col].dropna().astype(str).unique())
            rec[col] = rec[col].astype(str).apply(lambda v: v if v in known else "__UNSEEN__")
        combined_X = pd.concat([ref, rec], ignore_index=True)
        combined_y = np.concatenate([reference_y, recent_y])
        new_model.fit(combined_X, combined_y)
        return new_model, "Retrained with unseen categories mapped to '__UNSEEN__'."

    if action == "label_cleanup":
        # v1.0.3: actually remove suspicious rows, not just retrain on all.
        new_model = clone(model)
        combined_X = pd.concat([reference_X, recent_X], ignore_index=True)
        combined_y = np.concatenate([reference_y, recent_y])

        # Drop recent rows whose label an out-of-fold model confidently
        # contradicts. (The original model is NOT used: it is stale under drift,
        # so its confidence says nothing about whether a label is wrong.)
        keep_mask = np.ones(len(recent_X), dtype=bool)
        try:
            noise = detect_label_noise(model, recent_X.reset_index(drop=True), np.asarray(recent_y), task=task)
            keep_mask[noise.loc[noise["suspect"], "index"].to_numpy(dtype=int)] = False
        except Exception as exc:  # noqa: BLE001
            warnings.warn(f"label_cleanup: noise detection failed ({exc}); keeping all rows.")

        kept_X = recent_X[keep_mask]
        kept_y = np.asarray(recent_y)[keep_mask]
        if len(kept_y) < max(10, len(recent_y) // 4):
            # Not enough clean rows — fall back to full retrain
            new_model.fit(combined_X, combined_y)
            return new_model, "Retrained after label cleanup (fallback: insufficient clean rows)."

        new_combined_X = pd.concat([reference_X, kept_X], ignore_index=True)
        new_combined_y = np.concatenate([reference_y, kept_y])
        new_model.fit(new_combined_X, new_combined_y)
        return new_model, f"Retrained after dropping {int((~keep_mask).sum())} suspected mislabeled rows."

    if action == "segment_specific_handling":
        # v1.0.3: train one model per categorical segment.
        cat_cols = reference_X.select_dtypes(include=["object", "category"]).columns
        if len(cat_cols) == 0:
            # No categorical columns — fall back to combined retrain
            new_model = clone(model)
            combined_X = pd.concat([reference_X, recent_X], ignore_index=True)
            combined_y = np.concatenate([reference_y, recent_y])
            new_model.fit(combined_X, combined_y)
            return new_model, "Retrained on combined data (no categorical segments found)."

        # Build a per-segment model wrapper
        segment_col = cat_cols[0]
        combined_X = pd.concat([reference_X, recent_X], ignore_index=True)
        combined_y = np.concatenate([reference_y, recent_y])
        segments = combined_X[segment_col].astype(str).unique()
        segment_models = {}
        global_model = clone(model)
        global_model.fit(combined_X, combined_y)

        for seg in segments:
            mask = combined_X[segment_col].astype(str) == seg
            if mask.sum() < 20:
                continue
            seg_model = clone(model)
            try:
                seg_model.fit(combined_X[mask], combined_y[mask.values])
                segment_models[seg] = seg_model
            except Exception:
                continue

        wrapper = _SegmentModel(
            global_model=global_model,
            segment_models=segment_models,
            segment_col=segment_col,
            feature_columns=list(combined_X.columns),
        )
        return wrapper, f"Trained per-segment models for {len(segment_models)} segments in '{segment_col}'."

    # Fallback for unknown action
    new_model = clone(model)
    combined_X = pd.concat([reference_X, recent_X], ignore_index=True)
    combined_y = np.concatenate([reference_y, recent_y])
    new_model.fit(combined_X, combined_y)
    return new_model, "Retrained on combined data (fallback)."


class _SegmentModel:
    """Wrapper that dispatches predict() to per-segment sub-models."""

    def __init__(self, global_model, segment_models, segment_col, feature_columns):
        self.global_model = global_model
        self.segment_models = segment_models
        self.segment_col = segment_col
        self.feature_columns = feature_columns
        self.classes_ = getattr(global_model, "classes_", None)
        self.feature_importances_ = getattr(global_model, "feature_importances_", None)

    def predict(self, X: pd.DataFrame):
        X = X[self.feature_columns]
        result = self.global_model.predict(X)
        for seg, seg_model in self.segment_models.items():
            mask = X[self.segment_col].astype(str) == seg
            if mask.any():
                try:
                    result[mask.values] = seg_model.predict(X[mask])
                except Exception:
                    continue
        return result

    def predict_proba(self, X: pd.DataFrame):
        if not hasattr(self.global_model, "predict_proba"):
            raise AttributeError("Global model has no predict_proba.")
        X = X[self.feature_columns]
        result = self.global_model.predict_proba(X)
        for seg, seg_model in self.segment_models.items():
            if not hasattr(seg_model, "predict_proba"):
                continue
            mask = X[self.segment_col].astype(str) == seg
            if mask.any():
                try:
                    result[mask.values] = seg_model.predict_proba(X[mask])
                except Exception:
                    continue
        return result
