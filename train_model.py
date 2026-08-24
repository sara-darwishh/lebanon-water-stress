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

print("\n*** RUNNING RANDOM FOREST BALANCED EVALUATION ***\n")


# =========================================================
# 1. LOAD DATA
# =========================================================

df = pd.read_csv(
    "data/lebanon_water_stress_ml.csv"
)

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

df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)


# =========================================================
# 4. CREATE 3-MONTH CLIMATE FEATURES
# =========================================================

location_groups = df.groupby(
    ["latitude", "longitude"]
)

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

n_estimators = 400
max_features = "sqrt"

max_depth_values = [
    6, 8, 10
]

min_samples_leaf_values = [
    1, 5, 10
]

min_samples_split_values = [
    2, 10, 20
]

class_weight_values = [
    "balanced",
    "balanced_subsample"
]

thresholds = np.arange(
    0.05,
    0.96,
    0.025
)


parameter_combinations = list(
    product(
        max_depth_values,
        min_samples_leaf_values,
        min_samples_split_values,
        class_weight_values
    )
)


print(
    "\nNumber of Random Forest configurations:",
    len(parameter_combinations)
)


# =========================================================
# 10. GRID SEARCH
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

    model.fit(
        X_train,
        y_train
    )


    val_probability = (
        model.predict_proba(X_val)[:, 1]
    )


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
# 11. SORT AND SAVE RESULTS
# =========================================================

results_df = pd.DataFrame(results)

results_df = (
    results_df
    .sort_values(
        ["f1", "recall", "accuracy"],
        ascending=False
    )
    .reset_index(drop=True)
)


results_df.to_csv(
    "random_forest_full_tuning_results.csv",
    index=False
)


print("\n" + "=" * 110)
print("TOP 20 RANDOM FOREST RESULTS")
print("=" * 110)

print(
    results_df
    .head(20)
    .to_string(index=False)
)


# =========================================================
# 12. SELECT BEST F1 CONFIGURATION
# =========================================================
#
# We select using Water Stress F1 so the comparison with
# Logistic Regression and Decision Tree is fair.
#
# Recall remains especially important for this application,
# but we do not maximize recall at the expense of producing
# excessive false alarms.
# =========================================================

best_row = results_df.iloc[0]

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


print(
    "\nBEST RANDOM FOREST BASED ON WATER STRESS F1"
)

print("=" * 60)

print("n_estimators:", n_estimators)
print("max_depth:", best_max_depth)
print("min_samples_leaf:", best_min_samples_leaf)
print("min_samples_split:", best_min_samples_split)
print("max_features:", max_features)
print("class_weight:", best_class_weight)
print("decision threshold:", best_threshold)


# =========================================================
# 13. TRAIN FINAL MODEL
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
# 14. VALIDATION PREDICTIONS
# =========================================================

val_probability = (
    final_model.predict_proba(X_val)[:, 1]
)

y_val_pred = (
    val_probability >= best_threshold
).astype(int)


# =========================================================
# 15. METRICS
# =========================================================

train_accuracy = accuracy_score(
    y_train,
    final_model.predict(X_train)
)

val_accuracy = accuracy_score(
    y_val,
    y_val_pred
)

stress_precision = precision_score(
    y_val,
    y_val_pred,
    zero_division=0
)

stress_recall = recall_score(
    y_val,
    y_val_pred,
    zero_division=0
)

stress_f1 = f1_score(
    y_val,
    y_val_pred,
    zero_division=0
)


print("\nTraining Accuracy:")
print(train_accuracy)

print("\nValidation Accuracy:")
print(val_accuracy)

print("\nWater Stress Precision:")
print(stress_precision)

print("\nWater Stress Recall:")
print(stress_recall)

print("\nWater Stress F1:")
print(stress_f1)


# =========================================================
# 16. CLASSIFICATION REPORT
# =========================================================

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


# =========================================================
# 17. CONFUSION MATRIX
# =========================================================

cm = confusion_matrix(
    y_val,
    y_val_pred
)

print("\nValidation Confusion Matrix:")
print(cm)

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
# 18. FEATURE IMPORTANCE
# =========================================================

feature_importance = pd.DataFrame({
    "feature": features,
    "importance": final_model.feature_importances_
})

feature_importance = (
    feature_importance
    .sort_values(
        "importance",
        ascending=False
    )
    .reset_index(drop=True)
)


print("\nFEATURE IMPORTANCE")
print("=" * 60)

print(
    feature_importance.to_string(
        index=False
    )
)


# =========================================================
# 19. IMPORTANT
# =========================================================

print("\n" + "=" * 60)

print(
    "TEST SET (2025+) REMAINS COMPLETELY UNTOUCHED."
)

print(
    "Model selection used validation data only."
)

print("=" * 60)