import pandas as pd
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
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

# This is extremely important before creating
# time-based features.

df = df.sort_values(
    ["latitude", "longitude", "date"]
).reset_index(drop=True)


# =========================================================
# 3. CREATE MONTH / SEASON FEATURES
# =========================================================

df["month"] = df["date"].dt.month

# Month is cyclical:
# December (12) should be close to January (1).
#
# Therefore we represent month using sine and cosine.

df["month_sin"] = np.sin(
    2 * np.pi * df["month"] / 12
)

df["month_cos"] = np.cos(
    2 * np.pi * df["month"] / 12
)


# =========================================================
# 4. CREATE 3-MONTH CLIMATE FEATURES
# =========================================================

# Group rows belonging to the same location.

location_groups = df.groupby(
    ["latitude", "longitude"]
)


# -------------------------
# 3-month rainfall average
# -------------------------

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


# -------------------------
# 3-month temperature average
# -------------------------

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


# -------------------------
# 3-month soil moisture average
# -------------------------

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
# 5. CREATE SOIL-MOISTURE CHANGE
# =========================================================

# Current month's soil moisture
# minus previous month's soil moisture.
#
# Negative:
# soil is becoming drier.
#
# Positive:
# soil is becoming wetter.

df["soil_water_change"] = (
    location_groups["soil_water_1"]
    .diff()
)


# =========================================================
# 6. REMOVE ROWS WITHOUT ENOUGH HISTORY
# =========================================================

# The first two months of each location cannot have
# a complete 3-month average.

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
# 7. DEFINE FEATURES X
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

    # Soil-moisture trend
    "soil_water_change"
]


X = df[features]


# =========================================================
# 8. DEFINE TARGET y
# =========================================================

y = df["water_stress"]


print("\nX shape:", X.shape)
print("y shape:", y.shape)

print("\nNumber of features:", len(features))

print("\nFeatures used:")

for feature in features:
    print("-", feature)


# =========================================================
# 9. SPLIT DATA BY TIME
# =========================================================

# TRAIN:
# 2010 - 2022

train_mask = (
    df["date"] < "2023-01-01"
)


# VALIDATION:
# 2023 - 2024

val_mask = (
    (df["date"] >= "2023-01-01")
    &
    (df["date"] < "2025-01-01")
)


# TEST:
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
# 10. SCALE FEATURES
# =========================================================

scaler = StandardScaler()


# Learn scaling ONLY from training data

X_train_scaled = scaler.fit_transform(
    X_train
)


# Apply the exact same scaling to validation data

X_val_scaled = scaler.transform(
    X_val
)


# =========================================================
# 11. CREATE LOGISTIC REGRESSION
# =========================================================

logistic_model = LogisticRegression(
    max_iter=1000
)


# =========================================================
# 12. TRAIN MODEL
# =========================================================

logistic_model.fit(
    X_train_scaled,
    y_train
)


# =========================================================
# 13. GET PROBABILITY OF WATER STRESS
# =========================================================

y_val_probability = (
    logistic_model.predict_proba(
        X_val_scaled
    )[:, 1]
)


# =========================================================
# 14. TEST DIFFERENT THRESHOLDS
# =========================================================

thresholds = [
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]


print("\nTHRESHOLD COMPARISON")

print("-" * 65)

print(
    f"{'Threshold':<12}"
    f"{'Accuracy':<12}"
    f"{'Precision':<12}"
    f"{'Recall':<12}"
    f"{'F1':<12}"
)

print("-" * 65)


# =========================================================
# 15. FIND BEST THRESHOLD
# =========================================================

best_threshold = None
best_f1 = -1


for threshold in thresholds:

    y_pred = (
        y_val_probability >= threshold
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


    print(
        f"{threshold:<12.2f}"
        f"{accuracy:<12.3f}"
        f"{precision:<12.3f}"
        f"{recall:<12.3f}"
        f"{f1:<12.3f}"
    )


    if f1 > best_f1:

        best_f1 = f1
        best_threshold = threshold


# =========================================================
# 16. SHOW BEST THRESHOLD
# =========================================================

print("\nBest threshold:")
print(best_threshold)

print("Best Water Stress F1:")
print(best_f1)


# =========================================================
# 17. FINAL VALIDATION PREDICTIONS
# =========================================================

y_val_pred_best = (
    y_val_probability >= best_threshold
).astype(int)


# =========================================================
# 18. CLASSIFICATION REPORT
# =========================================================

print("\nClassification Report:")

print(
    classification_report(
        y_val,
        y_val_pred_best,
        target_names=[
            "No Stress",
            "Water Stress"
        ]
    )
)


# =========================================================
# 19. CONFUSION MATRIX
# =========================================================

print("\nConfusion Matrix:")

print(
    confusion_matrix(
        y_val,
        y_val_pred_best
    )
)