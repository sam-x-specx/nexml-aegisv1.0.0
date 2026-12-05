"""NEXML Case Study: Credit Card Fraud with Adversarial Concept Drift.

This generates a HARD dataset with:
    - Extreme class imbalance (0.2% fraud)
    - Feature drift (transaction amounts shift 10x)
    - Concept drift (fraud pattern changes)
    - Label noise (annotation errors)
    - Delayed labels (simulated via holdout split)
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nexml import NEXML, NEXMLConfig


def make_hard_fraud_data(n=20000, seed=0, drift_type="none"):
    """
    Generate a hard fraud dataset with configurable drift.
    
    drift_type:
        "none":       Training data distribution
        "amount":     Transaction amounts shift 10x (covariate shift)
        "concept":    Fraud labels flip for high-amount transactions (concept drift)
        "compound":   Both amount + concept drift + label noise
    """
    rng = np.random.default_rng(seed)
    n_features = 20

    # Base features: simulate PCA-like features
    X = rng.normal(0, 1, (n, n_features))

    # Transaction amount (log-normal)
    if drift_type in ("amount", "compound"):
        amount = rng.lognormal(mean=8.0, sigma=1.5, size=n)  # 10x bigger!
    else:
        amount = rng.lognormal(mean=5.0, sigma=1.0, size=n)

    # Time (seconds since start)
    time = rng.uniform(0, 172800, n)  # 48 hours

    df = pd.DataFrame(X, columns=[f"V{i+1}" for i in range(n_features)])
    df["Amount"] = amount
    df["Time"] = time

    # Generate fraud labels
    # Fraud is 0.2% base rate + correlated with V1..V5 + amount
    logit = -6.0 + 1.5 * df["V1"] - 1.2 * df["V2"] + 0.8 * df["V3"]
    prob = 1 / (1 + np.exp(-logit))
    y = (rng.random(n) < prob).astype(int)

    # Concept drift: In "compound", fraud pattern changes for high amounts
    if drift_type == "compound":
        # Previously, high amount was safe. Now, it's fraudulent.
        high_amount_mask = amount > np.percentile(amount, 80)
        # Flip 30% of high-amount labels
        flip_mask = high_amount_mask & (rng.random(n) < 0.30)
        y[flip_mask] = 1 - y[flip_mask]

    # Label noise (annotation errors)
    if drift_type == "compound":
        noise_mask = rng.random(n) < 0.15  # 15% noise
        y[noise_mask] = 1 - y[noise_mask]

    return df, y


def build_pipeline(n_features=20):
    """Preprocessing pipeline with scaling."""
    numeric = [f"V{i+1}" for i in range(n_features)] + ["Amount", "Time"]
    preprocessor = ColumnTransformer(
        transformers=[("num", StandardScaler(), numeric)],
        remainder="passthrough",
    )
    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100, random_state=42, class_weight="balanced"
        )),
    ])


def main():
    print("=" * 60)
    print("NEXML Case Study: Credit Card Fraud with Adversarial Drift")
    print("=" * 60)

    # 1. Reference data (normal operations)
    X_ref, y_ref = make_hard_fraud_data(n=30000, seed=0, drift_type="none")
    X_ref_train, X_holdout, y_ref_train, y_holdout = train_test_split(
        X_ref, y_ref, test_size=0.30, stratify=y_ref, random_state=42
    )

    # 2. Production data with COMPOUND drift
    # This simulates: Amount shift + Concept drift + 15% label noise
    X_prod, y_prod = make_hard_fraud_data(n=5000, seed=1, drift_type="compound")

    # Split production data into recent (for retraining) and validation (for testing)
    X_recent, X_val, y_recent, y_val = train_test_split(
        X_prod, y_prod, test_size=0.40, stratify=y_prod, random_state=42
    )

    # 3. Train baseline model
    print("\n[1/3] Training baseline model on reference data...")
    model = build_pipeline(n_features=20)
    model.fit(X_ref_train, y_ref_train)

    from sklearn.metrics import f1_score
    ref_pred = model.predict(X_holdout)
    ref_f1 = f1_score(y_holdout, ref_pred, zero_division=0)
    print(f"      Reference F1: {ref_f1:.4f}")

    # 4. Evaluate on drifted data (before NEXML)
    drift_pred = model.predict(X_val)
    drift_f1 = f1_score(y_val, drift_pred, zero_division=0)
    print(f"      Production F1 (before fix): {drift_f1:.4f}")
    print(f"      Performance drop: {ref_f1 - drift_f1:.4f}")

    # 5. Run NEXML
    print("\n[2/3] Running NEXML analysis...")
    engine = NEXML(
        model=model,
        task="classification",
        config=NEXMLConfig(
            task="classification",
            metric="f1",
            effect_size_threshold=0.05,
            min_performance_gain=0.01,
            auto_tune=True,
        ),
    )
    engine.fit(
        reference_data=X_ref_train,
        reference_target=y_ref_train,
        reference_holdout_data=X_holdout,
        reference_holdout_target=y_holdout,
    )
    report = engine.analyze(
        new_data=X_val,
        new_target=y_val,
        recent_labeled_data=X_recent,
        recent_labeled_target=y_recent,
        validation_data=X_val,
        validation_target=y_val,
        progress=True,
    )

    # 6. Print Report
    print("\n[3/3] NEXML Report")
    print("\n" + "=" * 60 + "\nL1 — EXECUTIVE SUMMARY\n" + "=" * 60)
    print(report.plain_english)

    print("\n" + "=" * 60 + "\nL2 — ENGINEERING REPORT\n" + "=" * 60)
    print(report.summary())

    print("\n" + "=" * 60 + "\nL3 — EXPERT DIAGNOSTICS\n" + "=" * 60)
    print(report.expert_diagnostics())


if __name__ == "__main__":
    main()
