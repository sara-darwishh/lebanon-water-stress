import pandas as pd


# -----------------------------
# 1. LOAD CLEAN DATA
# -----------------------------

df = pd.read_csv("data/lebanon_climate_clean.csv")

# Convert date from text into a real date
df["date"] = pd.to_datetime(df["date"])


# -----------------------------
# 2. SORT BY LOCATION AND DATE
# -----------------------------

# Make sure every location is ordered chronologically
df = df.sort_values(
    ["latitude", "longitude", "date"]
)


# -----------------------------
# 3. GET NEXT MONTH'S DATA
# -----------------------------

# Get the date of the next observation
# at the SAME geographic location
df["next_month_date"] = (
    df.groupby(["latitude", "longitude"])["date"]
    .shift(-1)
)

# Get next month's soil moisture
# at the SAME geographic location
df["next_month_soil_water"] = (
    df.groupby(["latitude", "longitude"])["soil_water_1"]
    .shift(-1)
)


# -----------------------------
# 4. VERIFY IT IS REALLY NEXT MONTH
# -----------------------------

# Calculate what the next calendar month should be
df["expected_next_month"] = (
    df["date"] + pd.offsets.MonthBegin(1)
)

# Check whether the next observation is actually
# exactly one month later
df["is_next_month"] = (
    df["next_month_date"] == df["expected_next_month"]
)

print("Valid next-month pairs:")
print(df["is_next_month"].value_counts())


# -----------------------------
# 5. REMOVE INVALID PAIRS
# -----------------------------

# Keep only rows where we genuinely have
# the following calendar month
df = df[df["is_next_month"]].copy()

print("\nRows after keeping valid next-month pairs:", len(df))


# -----------------------------
# 6. IDENTIFY THE TARGET MONTH
# -----------------------------

# Example:
# Current date = June 2020
# Next month = July 2020
# target_month = 7

df["target_month"] = df["next_month_date"].dt.month


# -----------------------------
# 7. CALCULATE DRYNESS THRESHOLD
# -----------------------------

# For each:
#   location + calendar month
#
# calculate the 20th percentile of historical
# next-month soil moisture.
#
# This represents unusually dry conditions
# for that particular location and season.
#
# The threshold is learned from the TRAINING years only
# (before 2023, the same cut as in train_model.py) and then
# applied unchanged to every year. Computing it over all
# years would let validation and test data shape the labels
# that the model is later graded on.

TRAIN_END = "2023-01-01"

historical = df[df["date"] < TRAIN_END]

dry_thresholds = (
    historical.groupby(
        ["latitude", "longitude", "target_month"]
    )["next_month_soil_water"]
    .quantile(0.20)
    .rename("dry_threshold")
    .reset_index()
)

df = df.merge(
    dry_thresholds,
    on=["latitude", "longitude", "target_month"],
    how="left"
)

# A location/month never seen in training has no threshold
missing = df["dry_threshold"].isna().sum()
print("\nRows without a training-period threshold (dropped):", missing)
df = df.dropna(subset=["dry_threshold"]).copy()


# -----------------------------
# 8. CREATE THE TARGET y
# -----------------------------

# water_stress = 1
#     next month's soil moisture is unusually low
#
# water_stress = 0
#     next month's soil moisture is not unusually low

df["water_stress"] = (
    df["next_month_soil_water"]
    <= df["dry_threshold"]
).astype(int)


# -----------------------------
# 9. DISPLAY EXAMPLES
# -----------------------------

pd.set_option("display.max_columns", None)

print("\nExamples with target:")

print(
    df[[
        "date",
        "next_month_date",
        "latitude",
        "longitude",
        "soil_water_1",
        "next_month_soil_water",
        "dry_threshold",
        "water_stress"
    ]].head(20)
)


# -----------------------------
# 10. CHECK TARGET DISTRIBUTION
# -----------------------------

print("\nTarget distribution:")

print(
    df["water_stress"].value_counts()
)

print("\nTarget percentages:")

print(
    df["water_stress"]
    .value_counts(normalize=True)
    * 100
)
# -----------------------------
# 11. SAVE ML DATASET
# -----------------------------

df.to_csv(
    "data/lebanon_water_stress_ml.csv",
    index=False
)

print("\nML dataset saved!")