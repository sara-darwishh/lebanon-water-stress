import pandas as pd
import numpy as np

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
# 3. CREATE SEASON FEATURES
# =========================================================

df["month"] = df["date"].dt.month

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
# 8. DEFINE FEATURES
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
# 9. TIME-BASED SPLIT
# =========================================================

# Training: 2010 - 2022

train_mask = (
    df["date"] < "2023-01-01"
)


# Validation: 2023 - 2024

val_mask = (
    (df["date"] >= "2023-01-01")
    &
    (df["date"] < "2025-01-01")
)


# Testing: 2025 - 2026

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
# 10. CREATE BEST RANDOM FOREST
# =========================================================

# These are the best hyperparameters found
# during our previous Random Forest tuning.

random_forest = RandomForestClassifier(

    n_estimators=200,

    max_depth=15,

    min_samples_split=50,

    min_samples_leaf=5,

    class_weight="balanced",

    max_features=0.7,

    random_state=42,

    n_jobs=-1
)


# =========================================================
# 11. TRAIN RANDOM FOREST
# =========================================================

print("\nTraining best Random Forest...")

random_forest.fit(
    X_train,
    y_train
)


# =========================================================
# 12. GET VALIDATION PROBABILITIES
# =========================================================

# predict_proba gives:
#
# probability of class 0
# probability of class 1
#
# [:, 1] means:
# probability of WATER STRESS

val_probabilities = random_forest.predict_proba(
    X_val
)[:, 1]


# =========================================================
# 13. TEST DIFFERENT THRESHOLDS
# =========================================================

thresholds = np.arange(
    0.10,
    0.61,
    0.05
)


print("\nRANDOM FOREST THRESHOLD COMPARISON")
print("-" * 75)

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
)

print("-" * 75)


best_threshold = None
best_f1 = -1

threshold_results = []


# =========================================================
# 14. EVALUATE EACH THRESHOLD
# =========================================================

for threshold in thresholds:

    # If predicted stress probability >= threshold:
    # predict Water Stress = 1
    #
    # Otherwise:
    # predict No Stress = 0

    y_val_pred = (
        val_probabilities >= threshold
    ).astype(int)


    accuracy = accuracy_score(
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


    threshold_results.append({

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
        f"{threshold:<12.2f}"
        f"{accuracy:<12.3f}"
        f"{precision:<12.3f}"
        f"{recall:<12.3f}"
        f"{f1:<12.3f}"
    )


    # Find threshold with highest
    # Water Stress F1

    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold


# =========================================================
# 15. SHOW BEST THRESHOLD
# =========================================================

print("\nBEST RANDOM FOREST THRESHOLD")
print("=" * 50)

print(
    "Best threshold:",
    round(best_threshold, 2)
)

print(
    "Best Water Stress F1:",
    best_f1
)


# =========================================================
# 16. FINAL VALIDATION PREDICTIONS
# =========================================================

best_val_pred = (
    val_probabilities >= best_threshold
).astype(int)


# =========================================================
# 17. FINAL VALIDATION METRICS
# =========================================================

print(
    "\nRandom Forest Validation Accuracy "
    "with Best Threshold:"
)

print(
    accuracy_score(
        y_val,
        best_val_pred
    )
)


print(
    "\nRandom Forest Validation Classification Report:"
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


print(
    "\nRandom Forest Validation Confusion Matrix:"
)

print(
    confusion_matrix(
        y_val,
        best_val_pred
    )
)


# =========================================================
# 18. TRAINING ACCURACY
# =========================================================

# For reference, use the normal 0.50 threshold
# when looking at training accuracy.

train_pred = random_forest.predict(
    X_train
)


print(
    "\nRandom Forest Training Accuracy:"
)

print(
    accuracy_score(
        y_train,
        train_pred
    )
)


# =========================================================
# 19. FEATURE IMPORTANCE
# =========================================================

feature_importance = pd.DataFrame({

    "feature":
        features,

    "importance":
        random_forest.feature_importances_
})


feature_importance = (
    feature_importance
    .sort_values(
        "importance",
        ascending=False
    )
    .reset_index(drop=True)
)


print(
    "\nRANDOM FOREST FEATURE IMPORTANCE"
)

print("=" * 60)

print(
    feature_importance.to_string(
        index=False
    )
)


# =========================================================
# 20. SAVE THRESHOLD RESULTS
# =========================================================

threshold_results_df = pd.DataFrame(
    threshold_results
)


threshold_results_df.to_csv(
    "random_forest_threshold_results.csv",
    index=False
)


print(
    "\nThreshold results saved to:"
)

print(
    "random_forest_threshold_results.csv"
)


# =========================================================
# 21. IMPORTANT
# =========================================================

print(
    "\nTest set remains untouched for final evaluation."
)