"""Compare Logistic Regression, Decision Tree and Random Forest on the validation period.

Run from the project folder:

    python src/compare_models.py

Every model uses the same features and time-based split (features.py). Each one gets its
decision threshold tuned on validation for the best water-stress F1, the same rule
train_model.py uses, so the comparison is fair. The test period is not touched here.
Results are saved to results/model_comparison.csv.
"""

import os
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import build_dataset

THRESHOLDS = np.arange(0.05, 0.96, 0.025)

MODELS = {
    # Logistic Regression needs scaled inputs; the scaler is fitted on training data only.
    "Logistic Regression": make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    ),
    # The configuration selected by train_model.py
    "Decision Tree": DecisionTreeClassifier(
        max_depth=10, min_samples_split=2, min_samples_leaf=50,
        class_weight="balanced", random_state=42,
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=20, class_weight="balanced",
        n_jobs=-1, random_state=42,
    ),
}


def best_threshold_scores(y_true, probability):
    """Scores at the threshold with the highest water-stress F1."""
    best = None
    for threshold in THRESHOLDS:
        predicted = (probability >= threshold).astype(int)
        f1 = f1_score(y_true, predicted, zero_division=0)
        if best is None or f1 > best["F1"]:
            best = {
                "Threshold": round(float(threshold), 3),
                "Accuracy": accuracy_score(y_true, predicted),
                "Precision": precision_score(y_true, predicted, zero_division=0),
                "Recall": recall_score(y_true, predicted, zero_division=0),
                "F1": f1,
            }
    return best


def main():
    data = build_dataset()
    rows = []

    for name, model in MODELS.items():
        print(f"Training {name}...")
        model.fit(data["X_train"], data["y_train"])
        probability = model.predict_proba(data["X_val"])[:, 1]
        rows.append({"Model": name, **best_threshold_scores(data["y_val"], probability)})

    table = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    table.to_csv("results/model_comparison.csv", index=False)

    shown = table.copy()
    for column in ["Accuracy", "Precision", "Recall", "F1"]:
        shown[column] = (shown[column] * 100).round(1).astype(str) + "%"
    print("\nValidation period (2023-2024), water-stress class:\n")
    print(shown.to_string(index=False))


if __name__ == "__main__":
    main()
