import pandas as pd
import numpy as np
from itertools import product

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("\n*** RUNNING LOGISTIC REGRESSION BALANCED EVALUATION ***\n")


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
# 9. STANDARDIZE FEATURES
# =========================================================
#
# Logistic Regression is sensitive to feature scale.
#
# IMPORTANT:
# Fit the scaler ONLY on training data.
# Then use the same scaler on validation and test data.
# This prevents data leakage.
# =========================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(
    X_train
)

X_val_scaled = scaler.transform(
    X_val
)

X_test_scaled = scaler.transform(
    X_test
)


# =========================================================
# 10. HYPERPARAMETER GRID
# =========================================================
#
# C controls regularization:
#
# Smaller C -> stronger regularization
# Larger C  -> weaker regularization
#
# We also compare normal class weighting with balanced
# weighting because Water Stress is the minority class.
# =========================================================

C_values = [
    0.001,
    0.01,
    0.1,
    1,
    10,
    100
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
        C_values,
        class_weight_values
    )
)


print(
    "\nNumber of Logistic Regression configurations:",
    len(parameter_combinations)
)


# =========================================================
# 11. GRID SEARCH
# =========================================================

results = []

print("\nTuning Logistic Regression...")


for i, (
    C,
    class_weight
) in enumerate(parameter_combinations):

    model = LogisticRegression(
        C=C,
        class_weight=class_weight,
        solver="liblinear",
        max_iter=2000,
        random_state=42
    )


    model.fit(
        X_train_scaled,
        y_train
    )


    val_probability = (
        model.predict_proba(
            X_val_scaled
        )[:, 1]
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
            "C": C,
            "class_weight": str(class_weight),
            "threshold": threshold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })


    print(
        f"[{i + 1}/{len(parameter_combinations)}] "
        f"C={C}, "
        f"class_weight={class_weight}"
    )


# =========================================================
# 12. SAVE AND SORT RESULTS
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


results_df.to_csv(
    "logistic_regression_full_tuning_results.csv",
    index=False
)


print("\n" + "=" * 100)
print("TOP 20 LOGISTIC REGRESSION RESULTS")
print("=" * 100)

print(
    results_df
    .head(20)
    .to_string(index=False)
)


# =========================================================
# 13. SELECT BEST F1 CONFIGURATION
# =========================================================
#
# We use Water Stress F1 for model selection because it
# balances precision and recall.
#
# We do NOT force extremely high recall because doing so
# could generate too many false Water Stress warnings.
#
# Accuracy, recall, precision and the confusion matrix will
# still be inspected before choosing the final algorithm.
# =========================================================

best_row = results_df.iloc[0]

best_C = float(
    best_row["C"]
)

best_class_weight = (
    None
    if best_row["class_weight"] == "None"
    else best_row["class_weight"]
)

best_threshold = float(
    best_row["threshold"]
)


print(
    "\nBEST LOGISTIC REGRESSION BASED ON WATER STRESS F1"
)

print("=" * 60)

print(
    "C:",
    best_C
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
# 14. TRAIN FINAL MODEL
# =========================================================

final_model = LogisticRegression(
    C=best_C,
    class_weight=best_class_weight,
    solver="liblinear",
    max_iter=2000,
    random_state=42
)


final_model.fit(
    X_train_scaled,
    y_train
)


# =========================================================
# 15. VALIDATION PREDICTIONS
# =========================================================

val_probability = (
    final_model.predict_proba(
        X_val_scaled
    )[:, 1]
)


y_val_pred = (
    val_probability >= best_threshold
).astype(int)


# =========================================================
# 16. METRICS
# =========================================================

train_predictions = (
    final_model.predict(
        X_train_scaled
    )
)


train_accuracy = accuracy_score(
    y_train,
    train_predictions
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
# 17. CLASSIFICATION REPORT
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
# 18. CONFUSION MATRIX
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
# 19. LOGISTIC REGRESSION COEFFICIENTS
# =========================================================
#
# Because features were standardized, the coefficient
# magnitudes are more directly comparable.
#
# Positive coefficient:
# pushes prediction toward Water Stress.
#
# Negative coefficient:
# pushes prediction toward No Stress.
# =========================================================

coefficient_df = pd.DataFrame({
    "feature": features,
    "coefficient": final_model.coef_[0]
})


coefficient_df["absolute_coefficient"] = (
    coefficient_df["coefficient"].abs()
)


coefficient_df = (
    coefficient_df
    .sort_values(
        "absolute_coefficient",
        ascending=False
    )
    .reset_index(drop=True)
)


print(
    "\nLOGISTIC REGRESSION COEFFICIENTS"
)

print("=" * 70)

print(
    coefficient_df.to_string(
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