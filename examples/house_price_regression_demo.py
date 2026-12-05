"""NEXML v1.0.2 — regression demo on synthetic house-price data.

Uses an honest three-way split (same pattern as the classification demo).
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from nexml import NEXML, NEXMLConfig


def make_regression_data(n=3000, seed=0, shift=False, noise=False):
    rng = np.random.default_rng(seed)
    sqft = rng.normal(1500 if not shift else 2200, 400, n).clip(300, 6000)
    bedrooms = rng.integers(1, 6, n)
    age = rng.integers(0, 80, n)
    location = rng.choice(["urban", "suburban", "rural"], n)
    condition = rng.choice(["poor", "fair", "good", "excellent"], n)

    location_bonus = {"urban": 80_000, "suburban": 30_000, "rural": 0}
    cond_mult = {"poor": 0.7, "fair": 0.9, "good": 1.0, "excellent": 1.2}

    price = (
        sqft * 120
        + bedrooms * 15_000
        - age * 800
        + np.array([location_bonus[l] for l in location])
    ) * np.array([cond_mult[c] for c in condition])
    price += rng.normal(0, 25_000, n)

    df = pd.DataFrame(
        {
            "sqft": sqft,
            "bedrooms": bedrooms,
            "age": age,
            "location": location,
            "condition": condition,
        }
    )
    y = price.astype(float)
    if noise:
        noise_idx = rng.choice(n, size=int(0.05 * n), replace=False)
        y[noise_idx] += rng.normal(0, 200_000, len(noise_idx))
    return df, y


def build_pipeline() -> Pipeline:
    numeric_cols = ["sqft", "bedrooms", "age"]
    categorical_cols = ["location", "condition"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", GradientBoostingRegressor(n_estimators=150, random_state=42)),
        ]
    )


def main():
    # 1. REFERENCE data (old distribution) — train baseline
    X_ref, y_ref = make_regression_data(n=3000, seed=0)
    X_ref_train, _, y_ref_train, _ = train_test_split(
        X_ref, y_ref, test_size=0.30, random_state=42
    )

    # 2. PRODUCTION data (shifted) — create three slices
    X_prod, y_prod = make_regression_data(n=1500, seed=1, shift=True, noise=True)

    X_recent, X_rest, y_recent, y_rest = train_test_split(
        X_prod, y_prod, test_size=0.50, random_state=42
    )
    X_val, X_new, y_val, y_new = train_test_split(
        X_rest, y_rest, test_size=0.50, random_state=42
    )

    # 3. Train baseline on REFERENCE distribution
    model = build_pipeline()
    model.fit(X_ref_train, y_ref_train)

    # 4. Run NEXML
    engine = NEXML(
        model=model,
        task="regression",
        config=NEXMLConfig(task="regression", metric="mae"),
    )
    engine.fit(reference_data=X_ref_train, reference_target=y_ref_train)
    report = engine.analyze(
        new_data=X_new,
        new_target=y_new,
        recent_labeled_data=X_recent,        # production data!
        recent_labeled_target=y_recent,
        validation_data=X_val,               # production holdout!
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
