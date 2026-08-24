import pandas as pd
import numpy as np
from itertools import product

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv("data/lebanon_water_stress_ml.csv")

df["date"] = pd.to_datetime(df["date"])


# =========================================================
# 2. SORT DATA
# =========================================================

df = df.sort_values(
    ["latitude", "longitude", "date"]
).reset_index(drop=True)


# =========================================================
# 3. CREATE MONTH / SEASON FEATURES
# =========================================================

df["month"] = df["date"].dt.month

df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)


# =========================================================
# 4. CREATE 3-MONTH CLIMATE FEATURES
# =========================================================

location_groups = df.groupby(["latitude", "longitude"])

df["precipitation_3m_avg"] = (
    location_groups["precipitation"]
    .rolling(window=3, min_periods=3)
    .mean()
    .reset_index(level=[0, 1], drop=True)
)

df["temperature_3m_avg"] = (
    location_groups["temperature"]
    .rolling(window=3, min_periods=3)
    .mean()
    .reset_index(level=[0, 1], drop=True)
)

df["soil_water_1_3m_avg"] = (
    location_groups["soil_water_1"]
    .rolling(window=3, min_periods=3)
    .mean()
    .reset_index(level=[0, 1], drop=True)
)


# =========================================================
# 5. CREATE SOIL-MOISTURE CHANGE
# =========================================================

df["soil_water_change"] = (
    location_groups["soil_water_1"].diff()
)


# =========================================================
# 6. REMOVE ROWS WITHOUT ENOUGH HISTORY
# =========================================================

df = df.dropna(
    subset=[
        "precipitation_3m_avg",
        "temperature_3m_avg",
        "soil_water_1_3m_avg",
        "soil_water_change"
    ]
).reset_index(drop=True)

print(
    "Rows after temporal feature engineering:",
    len(df)
)


# =========================================================
# 7. DEFINE FEATURES / TARGET
# =========================================================

features = [
    "latitude",
    "longitude",
    "dewpoint",
    "temperature",
    "soil_water_1",
    "soil_water_2",
    "soil_water_3",
    "solar_radiation",
    "potential_evaporation",
    "runoff",
    "evaporation",
    "precipitation",
    "wind_speed",
    "month_sin",
    "month_cos",
    "precipitation_3m_avg",
    "temperature_3m_avg",
    "soil_water_1_3m_avg",
    "soil_water_change"
]

X = df[features]
y = df["water_stress"]

print("\nX shape:", X.shape)
print("y shape:", y.shape)

print("\nNumber of features:", len(features))


# =========================================================
# 8. TIME-BASED SPLIT
# =========================================================
#
# Train:
#     everything before 2023
#
# Validation:
#     2023-2024
#
# Test:
#     2025+
#
# The test set remains untouched until final evaluation.
# =========================================================

train_mask = df["date"] < "2023-01-01"

val_mask = (
    (df["date"] >= "2023-01-01")
    & (df["date"] < "2025-01-01")
)

test_mask = df["date"] >= "2025-01-01"


X_train = X[train_mask]
y_train = y[train_mask]

X_val = X[val_mask]
y_val = y[val_mask]

X_test = X[test_mask]
y_test = y[test_mask]


print("\nTraining:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# =========================================================
# 9. RANDOM FOREST HYPERPARAMETERS
# =========================================================
#
# We use a reasonably small search because the previous
# experiments already showed where the useful region is.
#
# We do NOT need another 300-model search.
# =========================================================

n_estimators = 400

max_depth_values = [6, 8, 10]
min_samples_leaf_values = [1, 5, 10]
min_samples_split_values = [2, 10, 20]
class_weight_values = [
    "balanced",
    "balanced_subsample"
]

max_features = "sqrt"


# =========================================================
# 10. THRESHOLDS
# =========================================================
#
# Lower thresholds make the model more willing to predict
# Water Stress.
#
# Because missing Water Stress is considered more dangerous,
# we search for thresholds that maintain HIGH recall.
# =========================================================

thresholds = np.arange(
    0.10,
    0.61,
    0.025
)


# =========================================================
# 11. MINIMUM ACCEPTABLE WATER-STRESS RECALL
# =========================================================
#
# Our application behaves like an early-warning system.
#
# Therefore:
#
# False Negative:
#   actual stress but model says no stress
#
# is considered more costly than:
#
# False Positive:
#   no stress but model gives a warning
#
# We therefore require at least 85% recall.
# =========================================================

MIN_RECALL = 0.85


# =========================================================
# 12. CREATE PARAMETER COMBINATIONS
# =========================================================

parameter_combinations = list(product(
    max_depth_values,
    min_samples_leaf_values,
    min_samples_split_values,
    class_weight_values
))

print(
    "\nNumber of Random Forest configurations:",
    len(parameter_combinations)
)


# =========================================================
# 13. GRID SEARCH
# =========================================================

results = []

print("\nTuning Random Forest...")


for i, (
    max_depth,
    min_samples_leaf,
    min_samples_split,
    class_weight
) in enumerate(parameter_combinations):


    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        min_samples_split=min_samples_split,
        max_features=max_features,
        class_weight=class_weight,
        random_state=42,
        n_jobs=-1
    )


    # Train ONLY using training years
    model.fit(X_train, y_train)


    # Get probability of Water Stress
    val_probability = model.predict_proba(
        X_val
    )[:, 1]


    # Try different decision thresholds
    for threshold in thresholds:

        y_pred = (
            val_probability >= threshold
        ).astype(int)


        accuracy = accuracy_score(
            y_val,
            y_pred
        )

        precision = precision_score(
            y_val,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            y_pred,
            zero_division=0
        )


        results.append({
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
            "min_samples_split": min_samples_split,
            "class_weight": class_weight,
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })


    print(
        f"[{i + 1}/{len(parameter_combinations)}] "
        f"depth={max_depth}, "
        f"leaf={min_samples_leaf}, "
        f"split={min_samples_split}, "
        f"weight={class_weight}"
    )


# =========================================================
# 14. STORE ALL RESULTS
# =========================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "random_forest_tuning_results.csv",
    index=False
)


# =========================================================
# 15. KEEP ONLY HIGH-RECALL MODELS
# =========================================================

high_recall_results = results_df[
    results_df["recall"] >= MIN_RECALL
].copy()


print("\n" + "=" * 80)

print(
    f"MODELS WITH WATER STRESS RECALL >= "
    f"{MIN_RECALL:.0%}"
)

print("=" * 80)

print(
    "Number of acceptable model/threshold "
    "combinations:",
    len(high_recall_results)
)


# =========================================================
# 16. SELECT BEST HIGH-RECALL MODEL
# =========================================================
#
# Recall is constrained to >= 85%.
#
# Among those acceptable models, we maximize F1.
#
# This means we try to reduce false alarms while still
# maintaining strong Water Stress detection.
# =========================================================

if len(high_recall_results) == 0:

    print(
        "\nNo model achieved the required recall."
    )

    print(
        "Selecting the model with the highest "
        "recall instead."
    )

    best_row = results_df.sort_values(
        ["recall", "f1"],
        ascending=[False, False]
    ).iloc[0]

else:

    high_recall_results = (
        high_recall_results
        .sort_values(
            ["f1", "accuracy"],
            ascending=[False, False]
        )
        .reset_index(drop=True)
    )

    print(
        "\nTOP 15 HIGH-RECALL CONFIGURATIONS"
    )

    print("=" * 100)

    print(
        high_recall_results
        .head(15)
        .to_string(index=False)
    )

    best_row = high_recall_results.iloc[0]


# =========================================================
# 17. BEST CONFIGURATION
# =========================================================

best_max_depth = int(
    best_row["max_depth"]
)

best_min_samples_leaf = int(
    best_row["min_samples_leaf"]
)

best_min_samples_split = int(
    best_row["min_samples_split"]
)

best_class_weight = (
    best_row["class_weight"]
)

best_threshold = float(
    best_row["threshold"]
)


print("\nBEST RANDOM FOREST CONFIGURATION")

print("=" * 60)

print(
    "n_estimators:",
    n_estimators
)

print(
    "max_depth:",
    best_max_depth
)

print(
    "min_samples_leaf:",
    best_min_samples_leaf
)

print(
    "min_samples_split:",
    best_min_samples_split
)

print(
    "max_features:",
    max_features
)

print(
    "class_weight:",
    best_class_weight
)

print(
    "decision threshold:",
    best_threshold
)


# =========================================================
# 18. TRAIN SELECTED MODEL
# =========================================================

final_model = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=best_max_depth,
    min_samples_leaf=best_min_samples_leaf,
    min_samples_split=best_min_samples_split,
    max_features=max_features,
    class_weight=best_class_weight,
    random_state=42,
    n_jobs=-1
)

final_model.fit(
    X_train,
    y_train
)


# =========================================================
# 19. VALIDATION PREDICTIONS
# =========================================================

val_probability = (
    final_model.predict_proba(X_val)[:, 1]
)

y_val_pred = (
    val_probability >= best_threshold
).astype(int)


# =========================================================
# 20. FINAL VALIDATION RESULTS
# =========================================================

print("\nTraining Accuracy:")

print(
    accuracy_score(
        y_train,
        final_model.predict(X_train)
    )
)


print("\nValidation Accuracy:")

print(
    accuracy_score(
        y_val,
        y_val_pred
    )
)


print(
    "\nWater Stress Precision:"
)

print(
    precision_score(
        y_val,
        y_val_pred,
        zero_division=0
    )
)


print(
    "\nWater Stress Recall:"
)

print(
    recall_score(
        y_val,
        y_val_pred,
        zero_division=0
    )
)


print(
    "\nWater Stress F1:"
)

print(
    f1_score(
        y_val,
        y_val_pred,
        zero_division=0
    )
)


print(
    "\nValidation Classification Report:"
)

print(
    classification_report(
        y_val,
        y_val_pred,
        target_names=[
            "No Stress",
            "Water Stress"
        ]
    )
)


print(
    "\nValidation Confusion Matrix:"
)

cm = confusion_matrix(
    y_val,
    y_val_pred
)

print(cm)


# =========================================================
# 21. EXPLAIN CONFUSION MATRIX
# =========================================================

tn, fp, fn, tp = cm.ravel()

print("\nCONFUSION MATRIX BREAKDOWN")

print("=" * 60)

print(
    "Correct No Stress predictions:",
    tn
)

print(
    "False Water Stress alarms:",
    fp
)

print(
    "MISSED real Water Stress cases:",
    fn
)

print(
    "Correctly detected Water Stress cases:",
    tp
)


# =========================================================
# 22. FEATURE IMPORTANCE
# =========================================================

feature_importance = pd.DataFrame({
    "feature": features,
    "importance": final_model.feature_importances_
}).sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)


print("\nFEATURE IMPORTANCE")

print("=" * 60)

print(
    feature_importance.to_string(
        index=False
    )
)


# =========================================================
# 23. SAVE HIGH-RECALL RESULTS
# =========================================================

high_recall_results.to_csv(
    "random_forest_high_recall_results.csv",
    index=False
)


# =========================================================
# IMPORTANT
# =========================================================

print("\n" + "=" * 60)

print(
    "TEST SET (2025+) REMAINS COMPLETELY UNTOUCHED."
)

print(
    "Model selection was performed using validation "
    "data only."
)

print("=" * 60)