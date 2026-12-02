"""First reproducible dataset/leakage demonstration (NOT the autonomous agent).

Requires: numpy, scikit-learn
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    data = load_breast_cancer()
    X = data.data
    y = data.target
    indices = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Clean baseline: scaler is fitted only on training samples.
    pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pipeline.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, pipeline.predict(X_test))

    # Counterfactual experiment: change ONLY the test inputs.
    X_test_changed = X_test.copy()
    X_test_changed[:, 0] += 100.0

    clean_scaler_a = StandardScaler().fit(X_train)
    clean_scaler_b = StandardScaler().fit(X_train)

    # Leaky example: fitting preprocessing on train + held-out test.
    leaky_scaler_a = StandardScaler().fit(np.vstack([X_train, X_test]))
    leaky_scaler_b = StandardScaler().fit(
        np.vstack([X_train, X_test_changed])
    )

    delta_clean = np.max(np.abs(clean_scaler_a.mean_ - clean_scaler_b.mean_))
    delta_leaky = np.max(np.abs(leaky_scaler_a.mean_ - leaky_scaler_b.mean_))

    print(f"Dataset shape: {X.shape} | Missing cells: {np.isnan(X).sum()}")
    print(f"Class counts (0=malignant, 1=benign): {np.bincount(y).tolist()}")
    print(f"Train size: {len(train_idx)} | Test size: {len(test_idx)}")
    print(f"Clean test accuracy (illustrative only): {accuracy:.4f}")
    print(f"Clean scaler max mean change: {delta_clean:.6f}")
    print(f"Leaky scaler max mean change: {delta_leaky:.6f}")
    print("Interpretation: a correct train-fitted scaler is invariant to test-only changes.")
    print("This illustrates a verification rule; it is NOT yet an AI agent.")

    assert delta_clean == 0.0
    assert delta_leaky > 0.0


if __name__ == "__main__":
    main()
