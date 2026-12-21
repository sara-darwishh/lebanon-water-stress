import os
import pandas as pd
import numpy as np
from itertools import product

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\n*** RUNNING DECISION TREE BALANCED EVALUATION ***\n")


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
# 7. DEFINE FEATURES AND TARGET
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
# 9. HYPERPARAMETERS
# =========================================================

max_depth_values = [
    4, 5, 6, 7, 8, 10, 12, 15
]

min_samples_split_values = [
    2, 10, 20, 50
]

min_samples_leaf_values = [
    1, 5, 10, 20, 50
]

class_weight_values = [
    None,
    "balanced"
]

thresholds = np.arange(
    0.05,
    0.96,
    0.025
)


parameter_combinations = list(
    product(
        max_depth_values,
        min_samples_split_values,
        min_samples_leaf_values,
        class_weight_values
    )
)


print(
    "\nNumber of Decision Tree configurations:",
    len(parameter_combinations)
)


# =========================================================
# 10. GRID SEARCH
# =========================================================

results = []

print("\nTuning Decision Tree...")


for i, (
    max_depth,
    min_samples_split,
    min_samples_leaf,
    class_weight
) in enumerate(parameter_combinations):

    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    probabilities = model.predict_proba(
        X_val
    )[:, 1]


    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)


        accuracy = accuracy_score(
            y_val,
            predictions
        )

        precision = precision_score(
            y_val,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            predictions,
            zero_division=0
        )


        results.append({

            "max_depth":
                max_depth,

            "min_samples_split":
                min_samples_split,

            "min_samples_leaf":
                min_samples_leaf,

            "class_weight":
                str(class_weight),

            "threshold":
                threshold,

            "accuracy":
                accuracy,

            "precision":
                precision,

            "recall":
                recall,

            "f1":
                f1
        })


    print(
        f"[{i + 1}/{len(parameter_combinations)}] "
        f"depth={max_depth}, "
        f"leaf={min_samples_leaf}, "
        f"split={min_samples_split}, "
        f"weight={class_weight}"
    )


# =========================================================
# 11. RESULTS
# =========================================================

results_df = pd.DataFrame(
    results
)


results_df = (
    results_df
    .sort_values(
        ["f1", "recall", "accuracy"],
        ascending=False
    )
    .reset_index(drop=True)
)


os.makedirs("results", exist_ok=True)
results_df.to_csv(
    "results/decision_tree_full_tuning_results.csv",
    index=False
)


print("\n" + "=" * 100)
print("TOP 20 DECISION TREE RESULTS")
print("=" * 100)

print(
    results_df.head(20).to_string(
        index=False
    )
)


# =========================================================
# 12. BEST F1 MODEL
# =========================================================
#
# F1 balances precision and recall.
#
# We are NOT forcing extremely high recall because that can
# create too many false Water Stress alarms.
#
# We will inspect accuracy, precision, recall and the
# confusion matrix together before deciding on the final
# model.
#
# =========================================================

best_row = results_df.iloc[0]


best_max_depth = int(
    best_row["max_depth"]
)

best_min_samples_split = int(
    best_row["min_samples_split"]
)

best_min_samples_leaf = int(
    best_row["min_samples_leaf"]
)

best_class_weight = (
    None
    if best_row["class_weight"] == "None"
    else best_row["class_weight"]
)

best_threshold = float(
    best_row["threshold"]
)


print("\nBEST DECISION TREE BASED ON WATER STRESS F1")
print("=" * 60)

print(
    "max_depth:",
    best_max_depth
)

print(
    "min_samples_split:",
    best_min_samples_split
)

print(
    "min_samples_leaf:",
    best_min_samples_leaf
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
# 13. TRAIN BEST MODEL
# =========================================================

final_model = DecisionTreeClassifier(

    max_depth=best_max_depth,

    min_samples_split=
        best_min_samples_split,

    min_samples_leaf=
        best_min_samples_leaf,

    class_weight=
        best_class_weight,

    random_state=42
)


final_model.fit(
    X_train,
    y_train
)


# =========================================================
# 14. VALIDATION PREDICTIONS
# =========================================================

val_probability = (
    final_model.predict_proba(
        X_val
    )[:, 1]
)


y_val_pred = (
    val_probability
    >= best_threshold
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

print(
    "\nValidation Confusion Matrix:"
)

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
# 18. TREE COMPLEXITY
# =========================================================

print("\nDECISION TREE COMPLEXITY")
print("=" * 60)

print(
    "Actual Tree Depth:",
    final_model.get_depth()
)

print(
    "Number of Leaves:",
    final_model.get_n_leaves()
)


# =========================================================
# 19. FEATURE IMPORTANCE
# =========================================================

feature_importance = pd.DataFrame({

    "feature":
        features,

    "importance":
        final_model.feature_importances_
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
# 20. IMPORTANT
# =========================================================

print("\n" + "=" * 60)

print(
    "TEST SET (2025+) REMAINS COMPLETELY UNTOUCHED."
)

print(
    "Model selection used validation data only."
)

print("=" * 60)

# =========================================================
# FINAL TEST SET EVALUATION
# =========================================================
#
# The model and threshold have already been selected using
# training + validation data.
#
# The test set is evaluated ONCE to estimate performance on
# future unseen data.
#
# IMPORTANT:
# We do NOT change the model or threshold based on these
# results.
# =========================================================

print("\n")
print("=" * 70)
print("FINAL TEST SET EVALUATION — 2025+")
print("=" * 70)

# Get probability of Water Stress = 1
test_probability = final_model.predict_proba(X_test)[:, 1]

# Use the SAME threshold selected using validation data
y_test_pred = (
    test_probability >= best_threshold
).astype(int)


# ---------------------------------------------------------
# TEST METRICS
# ---------------------------------------------------------

test_accuracy = accuracy_score(
    y_test,
    y_test_pred
)

test_precision = precision_score(
    y_test,
    y_test_pred,
    zero_division=0
)

test_recall = recall_score(
    y_test,
    y_test_pred,
    zero_division=0
)

test_f1 = f1_score(
    y_test,
    y_test_pred,
    zero_division=0
)


print("\nTest Accuracy:")
print(test_accuracy)

print("\nWater Stress Test Precision:")
print(test_precision)

print("\nWater Stress Test Recall:")
print(test_recall)

print("\nWater Stress Test F1:")
print(test_f1)


# ---------------------------------------------------------
# CLASSIFICATION REPORT
# ---------------------------------------------------------

print("\nTest Classification Report:")

print(
    classification_report(
        y_test,
        y_test_pred,
        target_names=[
            "No Stress",
            "Water Stress"
        ]
    )
)


# ---------------------------------------------------------
# CONFUSION MATRIX
# ---------------------------------------------------------

test_cm = confusion_matrix(
    y_test,
    y_test_pred
)

print("\nTest Confusion Matrix:")
print(test_cm)

tn, fp, fn, tp = test_cm.ravel()


print("\nTEST CONFUSION MATRIX BREAKDOWN")
print("=" * 60)

print("Correct No Stress predictions:", tn)
print("False Water Stress alarms:", fp)
print("MISSED real Water Stress cases:", fn)
print("Correctly detected Water Stress cases:", tp)


print("\n" + "=" * 70)
print("FINAL MODEL EVALUATION COMPLETE")
print("No further tuning should be performed using the test set.")
print("=" * 70)