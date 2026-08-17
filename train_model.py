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

# Important before creating time-based features

df = df.sort_values(
    ["latitude", "longitude", "date"]
).reset_index(drop=True)


# =========================================================
# 3. CREATE SEASON FEATURES
# =========================================================

df["month"] = df["date"].dt.month

# Cyclical representation of month
df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)


# =========================================================
# 4. GROUP BY LOCATION
# =========================================================

location_groups = df.groupby(
    ["latitude", "longitude"]
)


# =========================================================
# 5. CREATE 3-MONTH FEATURES
# =========================================================

# 3-month precipitation average
df["precipitation_3m_avg"] = (
    location_groups["precipitation"]
    .rolling(
        window=3,
        min_periods=3
    )
    .mean()
    .reset_index(
        level=[0, 1],
        drop=True
    )
)


# 3-month temperature average
df["temperature_3m_avg"] = (
    location_groups["temperature"]
    .rolling(
        window=3,
        min_periods=3
    )
    .mean()
    .reset_index(
        level=[0, 1],
        drop=True
    )
)


# 3-month soil moisture average
df["soil_water_1_3m_avg"] = (
    location_groups["soil_water_1"]
    .rolling(
        window=3,
        min_periods=3
    )
    .mean()
    .reset_index(
        level=[0, 1],
        drop=True
    )
)


# =========================================================
# 6. CREATE SOIL MOISTURE CHANGE
# =========================================================

# Current soil moisture - previous month's soil moisture

df["soil_water_change"] = (
    location_groups["soil_water_1"]
    .diff()
)


# =========================================================
# 7. REMOVE ROWS WITHOUT ENOUGH HISTORY
# =========================================================

df = df.dropna(
    subset=[
        "precipitation_3m_avg",
        "temperature_3m_avg",
        "soil_water_1_3m_avg",
        "soil_water_change"
    ]
).copy()

df = df.reset_index(drop=True)


print(
    "Rows after temporal feature engineering:",
    len(df)
)


# =========================================================
# 8. DEFINE FEATURES X
# =========================================================

features = [

    # Location
    "latitude",
    "longitude",

    # Current climate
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

    # Season
    "month_sin",
    "month_cos",

    # Recent climate history
    "precipitation_3m_avg",
    "temperature_3m_avg",
    "soil_water_1_3m_avg",

    # Soil moisture trend
    "soil_water_change"
]


X = df[features]

y = df["water_stress"]


print("\nX shape:", X.shape)
print("y shape:", y.shape)

print("\nNumber of features:", len(features))


# =========================================================
# 9. TIME-BASED SPLIT
# =========================================================

# Training:
# 2010 - 2022

train_mask = (
    df["date"] < "2023-01-01"
)


# Validation:
# 2023 - 2024

val_mask = (
    (df["date"] >= "2023-01-01")
    &
    (df["date"] < "2025-01-01")
)


# Testing:
# 2025 - 2026

test_mask = (
    df["date"] >= "2025-01-01"
)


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
# 10. DEFINE HYPERPARAMETERS TO TEST
# =========================================================

# We deliberately keep this search reasonably small.
# We don't want to try thousands of combinations against
# the same validation set.

max_depth_values = [
    5,
    8,
    10,
    12,
    15
]

min_samples_split_values = [
    2,
    10,
    20,
    50
]

min_samples_leaf_values = [
    1,
    5,
    10,
    20,
    50
]

class_weight_values = [
    None,
    "balanced"
]


# =========================================================
# 11. CREATE ALL COMBINATIONS
# =========================================================

parameter_combinations = list(
    product(
        max_depth_values,
        min_samples_split_values,
        min_samples_leaf_values,
        class_weight_values
    )
)


print(
    "\nNumber of parameter combinations:",
    len(parameter_combinations)
)


# =========================================================
# 12. VARIABLES FOR BEST MODEL
# =========================================================

best_f1 = -1

best_parameters = None

best_model = None

results = []


# =========================================================
# 13. TEST EACH PARAMETER COMBINATION
# =========================================================

print("\nTuning Decision Tree...")

for (
    max_depth,
    min_samples_split,
    min_samples_leaf,
    class_weight
) in parameter_combinations:


    # Create model
    model = DecisionTreeClassifier(

        max_depth=max_depth,

        min_samples_split=min_samples_split,

        min_samples_leaf=min_samples_leaf,

        class_weight=class_weight,

        random_state=42
    )


    # Train
    model.fit(
        X_train,
        y_train
    )


    # Training predictions
    y_train_pred = model.predict(
        X_train
    )


    # Validation predictions
    y_val_pred = model.predict(
        X_val
    )


    # -----------------------------------------
    # Calculate metrics
    # -----------------------------------------

    train_accuracy = accuracy_score(
        y_train,
        y_train_pred
    )

    val_accuracy = accuracy_score(
        y_val,
        y_val_pred
    )

    precision = precision_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_val_pred,
        zero_division=0
    )


    # Save result
    results.append({

        "max_depth":
            max_depth,

        "min_samples_split":
            min_samples_split,

        "min_samples_leaf":
            min_samples_leaf,

        "class_weight":
            str(class_weight),

        "train_accuracy":
            train_accuracy,

        "validation_accuracy":
            val_accuracy,

        "precision":
            precision,

        "recall":
            recall,

        "f1":
            f1
    })


    # -----------------------------------------
    # Check if this is the best model
    # -----------------------------------------

    if f1 > best_f1:

        best_f1 = f1

        best_parameters = {
            "max_depth":
                max_depth,

            "min_samples_split":
                min_samples_split,

            "min_samples_leaf":
                min_samples_leaf,

            "class_weight":
                class_weight
        }

        best_model = model


# =========================================================
# 14. CONVERT RESULTS TO DATAFRAME
# =========================================================

results_df = pd.DataFrame(
    results
)


# Sort best F1 first

results_df = results_df.sort_values(
    "f1",
    ascending=False
).reset_index(drop=True)


# =========================================================
# 15. SHOW TOP 15 MODELS
# =========================================================

print("\nTOP 15 DECISION TREE CONFIGURATIONS")
print("=" * 100)

print(
    results_df.head(15).to_string(
        index=False
    )
)


# =========================================================
# 16. SHOW BEST PARAMETERS
# =========================================================

print("\nBEST PARAMETERS")
print("=" * 50)

print(
    "max_depth:",
    best_parameters["max_depth"]
)

print(
    "min_samples_split:",
    best_parameters["min_samples_split"]
)

print(
    "min_samples_leaf:",
    best_parameters["min_samples_leaf"]
)

print(
    "class_weight:",
    best_parameters["class_weight"]
)

print(
    "\nBest Water Stress F1:",
    best_f1
)


# =========================================================
# 17. BEST MODEL PREDICTIONS
# =========================================================

best_train_pred = best_model.predict(
    X_train
)

best_val_pred = best_model.predict(
    X_val
)


# =========================================================
# 18. TRAINING AND VALIDATION ACCURACY
# =========================================================

best_train_accuracy = accuracy_score(
    y_train,
    best_train_pred
)

best_val_accuracy = accuracy_score(
    y_val,
    best_val_pred
)


print("\nBest Tree Training Accuracy:")
print(best_train_accuracy)

print("\nBest Tree Validation Accuracy:")
print(best_val_accuracy)


# =========================================================
# 19. CLASSIFICATION REPORT
# =========================================================

print(
    "\nBest Tree Validation Classification Report:"
)

print(
    classification_report(
        y_val,
        best_val_pred,
        target_names=[
            "No Stress",
            "Water Stress"
        ]
    )
)


# =========================================================
# 20. CONFUSION MATRIX
# =========================================================

print(
    "\nBest Tree Validation Confusion Matrix:"
)

print(
    confusion_matrix(
        y_val,
        best_val_pred
    )
)


# =========================================================
# 21. TREE COMPLEXITY
# =========================================================

print("\nActual Tree Depth:")
print(
    best_model.get_depth()
)

print("\nNumber of Leaves:")
print(
    best_model.get_n_leaves()
)


# =========================================================
# 22. FEATURE IMPORTANCE
# =========================================================

feature_importance = pd.DataFrame({

    "feature":
        features,

    "importance":
        best_model.feature_importances_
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
# 23. SAVE TUNING RESULTS
# =========================================================

results_df.to_csv(
    "decision_tree_tuning_results.csv",
    index=False
)

print(
    "\nAll tuning results saved to:"
)

print(
    "decision_tree_tuning_results.csv"
)


# =========================================================
# IMPORTANT:
# DO NOT USE THE TEST SET YET.
# =========================================================

print(
    "\nTest set remains untouched for final model evaluation."
)