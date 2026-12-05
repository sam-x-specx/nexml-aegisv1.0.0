"""NEXML applied to the real Iris dataset with simulated drift and bad labels."""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from nexml import NEXML, NEXMLConfig

def main():
    # 1. Load real Iris data
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target

    # Split into train and holdout
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
    X_recent, X_val, y_recent, y_val = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    # 2. Simulate Production Drift (Shift Petal Length) and Label Noise
    X_new = X_val.copy()
    X_new["petal length (cm)"] += 1.5 # Sensor drift!
    
    y_new = y_val.copy()
    # Flip 15% of the labels
    flip_idx = np.random.choice(len(y_new), size=int(0.15 * len(y_new)), replace=False)
    y_new[flip_idx] = (y_new[flip_idx] + 1) % 3

    # 3. Train baseline model
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X_train, y_train)

    # 4. Run NEXML
    print("Running NEXML on Iris Dataset...")
    engine = NEXML(model=model, task="classification", config=NEXMLConfig(task="classification", metric="accuracy"))
    engine.fit(reference_data=X_train, reference_target=y_train)
    
    report = engine.analyze(
        new_data=X_new,
        new_target=y_new,
        recent_labeled_data=X_new,
        recent_labeled_target=y_new,
        validation_data=X_val,
        validation_target=y_val,
        progress=True
    )

    print("\n" + "="*60 + "\nL1 — EXECUTIVE SUMMARY\n" + "="*60)
    print(report.plain_english)

if __name__ == "__main__":
    main()
