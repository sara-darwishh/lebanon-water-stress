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
 
df["soil_water_change"] = location_groups["soil_water_1"].diff()
 
 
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
 
print("Rows after temporal feature engineering:", len(df))
 
 
# =========================================================
# 7. DEFINE FEATURES / TARGET
# =========================================================
 
features = [
    "latitude", "longitude",
    "dewpoint", "temperature",
    "soil_water_1", "soil_water_2", "soil_water_3",
    "solar_radiation", "potential_evaporation", "runoff",
    "evaporation", "precipitation", "wind_speed",
    "month_sin", "month_cos",
    "precipitation_3m_avg", "temperature_3m_avg", "soil_water_1_3m_avg",
    "soil_water_change"
]
 
X = df[features]
y = df["water_stress"]
 
print("\nX shape:", X.shape)
print("y shape:", y.shape)
 
 
# =========================================================
# 8. TIME-BASED SPLIT
# =========================================================
 
train_mask = df["date"] < "2023-01-01"
val_mask = (df["date"] >= "2023-01-01") & (df["date"] < "2025-01-01")
test_mask = df["date"] >= "2025-01-01"          # kept untouched
 
X_train, y_train = X[train_mask], y[train_mask]
X_val, y_val = X[val_mask], y[val_mask]
X_test, y_test = X[test_mask], y[test_mask]
 
print("\nTraining:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)
 
 
# =========================================================
# 9. HYPERPARAMETER GRID
# =========================================================
# class_weight="balanced" matters most here: without it the
# tree learns to just predict "No Stress" most of the time.
 
max_depth_values = [4, 5, 6, 7, 8, 10, 12, 15]
min_samples_split_values = [2, 10, 20, 50]
min_samples_leaf_values = [1, 5, 10, 20, 50]
class_weight_values = [None, "balanced"]
 
# We also tune the DECISION THRESHOLD instead of relying on
# the default 0.5 cutoff. This is applied on top of every
# hyperparameter combination below.
thresholds = np.arange(0.05, 0.96, 0.025)
 
parameter_combinations = list(product(
    max_depth_values,
    min_samples_split_values,
    min_samples_leaf_values,
    class_weight_values
))
 
print("\nNumber of parameter combinations:", len(parameter_combinations))
 
 
# =========================================================
# 10. GRID SEARCH (hyperparameters x threshold)
# =========================================================
 
results = []
 
print("\nTuning Decision Tree...")
 
for (max_depth, min_samples_split, min_samples_leaf, class_weight) in parameter_combinations:
 
    model = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        class_weight=class_weight,
        random_state=42
    )
 
    model.fit(X_train, y_train)
 
    val_probability = model.predict_proba(X_val)[:, 1]
 
    best_f1_for_combo = -1
    best_threshold_for_combo = None
    best_precision_for_combo = None
    best_recall_for_combo = None
 
    for threshold in thresholds:
 
        y_pred = (val_probability >= threshold).astype(int)
 
        f1 = f1_score(y_val, y_pred, zero_division=0)
 
        if f1 > best_f1_for_combo:
            best_f1_for_combo = f1
            best_threshold_for_combo = threshold
            best_precision_for_combo = precision_score(y_val, y_pred, zero_division=0)
            best_recall_for_combo = recall_score(y_val, y_pred, zero_division=0)
 
    results.append({
        "max_depth": max_depth,
        "min_samples_split": min_samples_split,
        "min_samples_leaf": min_samples_leaf,
        "class_weight": str(class_weight),
        "best_threshold": best_threshold_for_combo,
        "val_f1": best_f1_for_combo,
        "val_precision": best_precision_for_combo,
        "val_recall": best_recall_for_combo
    })
 
 
results_df = pd.DataFrame(results).sort_values(
    "val_f1", ascending=False
).reset_index(drop=True)
 
results_df.to_csv("decision_tree_tuning_results.csv", index=False)
 
print("\nTOP 15 DECISION TREE CONFIGURATIONS")
print("=" * 100)
print(results_df.head(15).to_string(index=False))
 
 
# =========================================================
# 11. TRAIN FINAL MODEL WITH BEST CONFIGURATION
# =========================================================
 
best_row = results_df.iloc[0]
 
best_max_depth = int(best_row["max_depth"])
best_min_samples_split = int(best_row["min_samples_split"])
best_min_samples_leaf = int(best_row["min_samples_leaf"])
best_class_weight = None if best_row["class_weight"] == "None" else best_row["class_weight"]
best_threshold = best_row["best_threshold"]
 
print("\nBEST CONFIGURATION")
print("=" * 50)
print("max_depth:", best_max_depth)
print("min_samples_split:", best_min_samples_split)
print("min_samples_leaf:", best_min_samples_leaf)
print("class_weight:", best_class_weight)
print("decision threshold:", best_threshold)
 
final_model = DecisionTreeClassifier(
    max_depth=best_max_depth,
    min_samples_split=best_min_samples_split,
    min_samples_leaf=best_min_samples_leaf,
    class_weight=best_class_weight,
    random_state=42
)
 
final_model.fit(X_train, y_train)
 
 
# =========================================================
# 12. FINAL VALIDATION PREDICTIONS AT BEST THRESHOLD
# =========================================================
 
val_probability = final_model.predict_proba(X_val)[:, 1]
y_val_pred = (val_probability >= best_threshold).astype(int)
 
print("\nTraining Accuracy:")
print(accuracy_score(y_train, final_model.predict(X_train)))
 
print("\nValidation Accuracy:")
print(accuracy_score(y_val, y_val_pred))
 
print("\nValidation Classification Report:")
print(
    classification_report(
        y_val, y_val_pred,
        target_names=["No Stress", "Water Stress"]
    )
)
 
print("\nValidation Confusion Matrix:")
print(confusion_matrix(y_val, y_val_pred))
 
 
# =========================================================
# 13. TREE COMPLEXITY
# =========================================================
 
print("\nActual Tree Depth:", final_model.get_depth())
print("Number of Leaves:", final_model.get_n_leaves())
 
 
# =========================================================
# 14. FEATURE IMPORTANCE
# =========================================================
 
feature_importance = pd.DataFrame({
    "feature": features,
    "importance": final_model.feature_importances_
}).sort_values("importance", ascending=False).reset_index(drop=True)
 
print("\nFEATURE IMPORTANCE")
print("=" * 60)
print(feature_importance.to_string(index=False))
 
 
# =========================================================
# IMPORTANT
# =========================================================
 
print("\nTest set remains untouched.")