import xarray as xr
import pandas as pd
import numpy as np
import geopandas as gpd


# -----------------------------
# 1. LOAD THE ERA5 DATA
# -----------------------------

data = xr.open_dataset("data/era5_lebanon.nc")

# Convert the xarray dataset into a Pandas DataFrame
df = data.to_dataframe().reset_index()


# -----------------------------
# 2. RENAME COLUMNS
# -----------------------------

df = df.rename(columns={
    "valid_time": "date",
    "d2m": "dewpoint",
    "t2m": "temperature",
    "swvl1": "soil_water_1",
    "swvl2": "soil_water_2",
    "swvl3": "soil_water_3",
    "ssrd": "solar_radiation",
    "pev": "potential_evaporation",
    "ro": "runoff",
    "e": "evaporation",
    "u10": "wind_u",
    "v10": "wind_v",
    "tp": "precipitation"
})


# -----------------------------
# 3. CONVERT UNITS
# -----------------------------

# Temperature: Kelvin -> Celsius
df["temperature"] = df["temperature"] - 273.15
df["dewpoint"] = df["dewpoint"] - 273.15

# Water measurements: metres -> millimetres
df["precipitation"] = df["precipitation"] * 1000
df["runoff"] = df["runoff"] * 1000
df["evaporation"] = df["evaporation"] * 1000
df["potential_evaporation"] = df["potential_evaporation"] * 1000


# -----------------------------
# 4. FEATURE ENGINEERING
# -----------------------------

# Calculate wind speed using the U and V wind components
df["wind_speed"] = np.sqrt(
    df["wind_u"] ** 2 + df["wind_v"] ** 2
)


# -----------------------------
# 5. DATA CLEANING
# -----------------------------

print("Rows before cleaning:", len(df))

# Remove ERA5 technical columns
df = df.drop(columns=["number", "expver"])

# Remove rows containing missing values
df = df.dropna()

print("Rows after removing missing values:", len(df))

# We have wind_speed now, so remove the original components
df = df.drop(columns=["wind_u", "wind_v"])

# Reset row numbers
df = df.reset_index(drop=True)


# -----------------------------
# 6. LOAD LEBANON BOUNDARY
# -----------------------------

lebanon = gpd.read_file(
    "data/boundaries/LBN_ADM0.geojson"
)


# -----------------------------
# 7. CREATE GEOGRAPHIC POINTS
# -----------------------------

# Convert every longitude/latitude pair into a geographic point
geo_df = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(
        df["longitude"],
        df["latitude"]
    ),
    crs="EPSG:4326"
)

print("Rows before Lebanon filtering:", len(geo_df))


# -----------------------------
# 8. KEEP ONLY POINTS IN LEBANON
# -----------------------------

geo_df = gpd.sjoin(
    geo_df,
    lebanon,
    how="inner",
    predicate="within"
)

print("Rows after Lebanon filtering:", len(geo_df))


# -----------------------------
# 9. REMOVE GEOGRAPHIC JOIN COLUMNS
# -----------------------------

# Keep only the climate columns we need
geo_df = geo_df[[
    "date",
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
    "wind_speed"
]]

# Reset the row numbers again after geographic filtering
geo_df = geo_df.reset_index(drop=True)


# -----------------------------
# 10. DISPLAY FINAL CLEAN DATA
# -----------------------------

pd.set_option("display.max_columns", None)

print("\nFinal cleaned Lebanon dataset:")
print(geo_df.head())

print("\nFinal number of rows:", len(geo_df))
print("Final number of columns:", len(geo_df.columns))

geo_df.to_csv(
    "data/lebanon_climate_clean.csv",
    index=False
)

print("\nClean dataset saved!")