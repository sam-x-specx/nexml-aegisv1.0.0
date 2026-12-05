"""NEXML v1.0.4 — classification demo with realistic protocol.

Data flow:
    X_ref_train     → train baseline model
    X_recent        → production-distribution labels for RETRAINING (shifted)
    X_val           → production-distribution HELD-OUT slice for VALIDATION (shifted)
    X_new           → incoming production data for DRIFT DETECTION (shifted, no labels)
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from nexml import NEXML, NEXMLConfig


def make_dataset(n=3000, seed=0, shift=False, label_noise=False):
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(mean=7.5 if not shift else 8.5, sigma=1.0, size=n)
    frequency = rng.poisson(lam=3 if not shift else 8, size=n)
    account_age = rng.integers(1, 365, size=n)
    location = rng.choice(["IN", "US", "UK", "SG"], size=n)
    device = rng.choice(["android", "ios", "web"], size=n)
    df = pd.DataFrame(
        {
            "amount": amount,
            "frequency": frequency,
            "account_age": account_age,
            "location": location,
            "device": device,
        }
    )
    logits = 0.0004 * amount + 0.35 * frequency - 0.004 * account_age
    prob = 1 / (1 + np.exp(-(logits - 3.5)))
    y = (rng.random(n) < prob).astype(int)
    if label_noise:
        noise_mask = rng.random(n) < 0.08
        y[noise_mask] = 1 - y[noise_mask]
    return df, y


def build_pipeline() -> Pipeline:
    numeric_cols = ["amount", "frequency", "account_age"]
    categorical_cols = ["location", "device"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=150, random_state=42)),
        ]
    )


def main():
    # 1. REFERENCE data (old distribution) — train baseline
    X_ref, y_ref = make_dataset(n=3000, seed=0, shift=False)
    X_ref_train, _, y_ref_train, _ = train_test_split(
        X_ref, y_ref, test_size=0.30, stratify=y_ref, random_state=42
    )

    # 2. PRODUCTION data (shifted distribution) — three slices:
    #    recent (for retraining) / val (for validation) / new (for drift detection)
    X_prod, y_prod = make_dataset(n=2000, seed=1, shift=True, label_noise=True)

    X_recent, X_rest, y_recent, y_rest = train_test_split(
        X_prod, y_prod, test_size=0.50, stratify=y_prod, random_state=42
    )
    X_val, X_new, y_val, y_new = train_test_split(
        X_rest, y_rest, test_size=0.50, stratify=y_rest, random_state=42
    )

    # 3. Train baseline on REFERENCE distribution
    model = build_pipeline()
    model.fit(X_ref_train, y_ref_train)

    # 4. Run NEXML
    engine = NEXML(
        model=model,
        task="classification",
        config=NEXMLConfig(task="classification"),
    )
    engine.fit(reference_data=X_ref_train, reference_target=y_ref_train)
    report = engine.analyze(
        new_data=X_new,
        new_target=y_new,
        recent_labeled_data=X_recent,        # shifted, recent, labeled
        recent_labeled_target=y_recent,
        validation_data=X_val,               # shifted, held-out, labeled
        validation_target=y_val,
    )

    print("\n" + "=" * 60 + "\nL1 — EXECUTIVE SUMMARY\n" + "=" * 60)
    print(report.plain_english)
    print("\n" + "=" * 60 + "\nL2 — ENGINEERING REPORT\n" + "=" * 60)
    print(report.summary())
    print("\n" + "=" * 60 + "\nL3 — EXPERT DIAGNOSTICS\n" + "=" * 60)
    print(report.expert_diagnostics())


if __name__ == "__main__":
    main()
