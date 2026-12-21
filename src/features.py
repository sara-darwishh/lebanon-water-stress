"""Shared feature engineering and time-based split.

Used by both train_model.py and compare_models.py, so every model is
trained and judged on exactly the same rows, features and periods.
"""

import numpy as np
import pandas as pd

DATA_PATH = "data/lebanon_water_stress_ml.csv"

TRAIN_END = "2023-01-01"   # training:   before 2023
VAL_END = "2025-01-01"     # validation: 2023-2024, test: 2025+

FEATURES = [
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
    "soil_water_change",
]


def build_dataset(path=DATA_PATH):
    """Load the ML dataset, add temporal features and split it by time.

    Returns a dict with X_train, y_train, X_val, y_val, X_test, y_test
    and the full DataFrame (df).
    """

    # 1. Load and sort: every location in chronological order
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["latitude", "longitude", "date"]).reset_index(drop=True)

    # 2. Season as a circle, so December and January are neighbours
    df["month"] = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # 3. Three-month averages and the monthly soil-moisture change
    groups = df.groupby(["latitude", "longitude"])

    for column, new_column in [
        ("precipitation", "precipitation_3m_avg"),
        ("temperature", "temperature_3m_avg"),
        ("soil_water_1", "soil_water_1_3m_avg"),
    ]:
        df[new_column] = (
            groups[column]
            .rolling(window=3, min_periods=3)
            .mean()
            .reset_index(level=[0, 1], drop=True)
        )

    df["soil_water_change"] = groups["soil_water_1"].diff()

    # 4. A rolling window counts ROWS. If a month is missing for a
    #    location, three rows can span more than three months, so
    #    keep these features only when the months really are consecutive.
    previous_1 = groups["date"].shift(1)
    previous_2 = groups["date"].shift(2)
    one_month_back = df["date"] - pd.DateOffset(months=1)
    two_months_back = df["date"] - pd.DateOffset(months=2)

    consecutive_2 = (previous_1 == one_month_back) & (previous_2 == two_months_back)
    consecutive_1 = previous_1 == one_month_back

    df.loc[~consecutive_2, ["precipitation_3m_avg", "temperature_3m_avg", "soil_water_1_3m_avg"]] = np.nan
    df.loc[~consecutive_1, "soil_water_change"] = np.nan

    # 5. Drop rows without enough history
    df = df.dropna(subset=FEATURES).reset_index(drop=True)
    print("Rows after temporal feature engineering:", len(df))

    # 6. Time-based split
    X = df[FEATURES]
    y = df["water_stress"]

    train = df["date"] < TRAIN_END
    val = (df["date"] >= TRAIN_END) & (df["date"] < VAL_END)
    test = df["date"] >= VAL_END

    print("Training:", int(train.sum()), " Validation:", int(val.sum()), " Test:", int(test.sum()))

    return {
        "df": df,
        "X_train": X[train], "y_train": y[train],
        "X_val": X[val], "y_val": y[val],
        "X_test": X[test], "y_test": y[test],
    }
