# Lebanon Water Stress Detection

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/xarray-ERA5%20NetCDF-6366f1?style=flat-square" alt="xarray">
  <img src="https://img.shields.io/badge/GeoPandas-139C5A?style=flat-square" alt="GeoPandas">
</p>

A machine learning project for detecting water stress across Lebanon using historical climate, soil, and geographic data.

> **In one line:** a Decision Tree trained on climate data up to 2022 flags next-month water stress with **76.4% recall on 2023–2024** and **55.1% recall on unseen 2025+ data**, and the drop is reported honestly as a sign of how hard it is to predict the future.

```mermaid
flowchart LR
    A[ERA5 climate data<br/>NetCDF] --> B[explore_data.py<br/>clip to Lebanon,<br/>clean, convert units]
    B --> C[prepare_target.py<br/>next-month target:<br/>water_stress]
    C --> D[train_model.py<br/>19 features,<br/>time-based split]
    D --> E[Tune on 2023–2024<br/>pick best F1]
    E --> F[Test once<br/>on 2025+]
```

## Project Overview

The goal of this project is to investigate whether environmental and climate variables can be used to identify water-stress conditions across different locations in Lebanon.

The project combines geographic information with climate variables such as precipitation, temperature, soil moisture, solar radiation, evaporation, runoff, and wind speed.

Because climate conditions change over time, the project uses a time-based machine learning workflow rather than randomly splitting observations.

## Data Processing

The dataset was prepared by:

- Filtering geographic points to locations inside Lebanon
- Sorting observations by location and date
- Cleaning and preprocessing climate variables
- Creating a binary `water_stress` target
- Creating temporal and seasonal features

Raw climate data is not stored in this repository because of its size.

## How water stress is defined

There is no ground-truth "water stress" label for Lebanon, so the target is built from the data itself (`src/prepare_target.py`):

1. For every location, each month is paired with the **next calendar month** at the same location. Pairs with a missing month in between are dropped.
2. For each **location and calendar month**, the **20th percentile** of next-month top-layer soil moisture is computed from the **training years only** (before 2023). This is what counts as unusually dry for that place and season, and it is applied unchanged to the validation and test years, so they never shape their own labels.
3. `water_stress = 1` when next month's soil moisture is **at or below** that threshold, otherwise `0`.

So the model answers: *given this month's conditions, will next month be unusually dry for this place and time of year?*

## Feature Engineering

The final models use 19 features, including the original environmental variables and engineered temporal features.

These include:

- Latitude and longitude
- Temperature and dew point
- Precipitation
- Soil moisture at multiple depths
- Solar radiation
- Potential evaporation
- Runoff
- Evaporation
- Wind speed
- Seasonal sine and cosine features
- 3-month average precipitation
- 3-month average temperature
- 3-month average soil moisture
- Soil-moisture change

## Time-Based Data Split

To better represent prediction on future climate observations, the dataset was split chronologically:

- **Training:** before 2023
- **Validation:** 2023–2024
- **Test:** 2025+

The test set remained untouched during model development and model selection.

## Models

Three classification algorithms were evaluated:

- Logistic Regression
- Decision Tree
- Random Forest

Hyperparameters and classification thresholds were selected using validation data.

Because water stress is the minority class, evaluation focused not only on accuracy but also on precision, recall, F1-score, and the confusion matrix.

## Validation Results

Reproduce this table with `python src/compare_models.py`. Every model uses the same features and split, and gets its threshold tuned on validation for the best water-stress F1.

![Validation comparison of the three models](assets/validation_comparison.png)

| Model | Accuracy | Water Stress Precision | Water Stress Recall | Water Stress F1 |
|---|---:|---:|---:|---:|
| Logistic Regression | 43.8% | 22.1% | 77.1% | 34.4% |
| Decision Tree | 63.5% | 31.3% | 76.4% | 44.4% |
| Random Forest | 43.5% | 24.1% | 91.1% | 38.1% |

The Decision Tree provided the strongest overall balance and achieved the highest Water Stress F1-score on the validation period.

Although the Random Forest achieved higher recall, it generated substantially more false water-stress alarms. The Decision Tree therefore provided a better balance between detecting water stress and limiting false positives.

## Final Model

The selected Decision Tree uses:

- `max_depth = 10`
- `min_samples_split = 2`
- `min_samples_leaf = 50`
- `class_weight = "balanced"`
- Decision threshold = `0.45`

## Final Test Results

After model selection was completed, the Decision Tree was evaluated once on the untouched 2025+ test set.

| Metric | Result |
|---|---:|
| Accuracy | 53.3% |
| Water Stress Precision | 33.6% |
| Water Stress Recall | 55.1% |
| Water Stress F1 | 41.7% |

The final test confusion matrix was:

<img src="assets/test_confusion_matrix.png" alt="Final test confusion matrix" width="420">

| | Predicted No Stress | Predicted Water Stress |
|---|---:|---:|
| Actual No Stress | 645 | 584 |
| Actual Water Stress | 240 | 295 |

The decrease in recall between the validation and future test periods indicates that temporal generalization remains an important challenge.

No further model or threshold tuning was performed using the test set.

## Feature Importance

The most influential features in the final Decision Tree were:

1. Solar radiation
2. Precipitation
3. 3-month average precipitation
4. Soil-moisture change
5. Seasonal information

Solar radiation, precipitation, recent precipitation history, and soil-moisture change accounted for a large portion of the Decision Tree's feature importance.

Feature importance indicates how strongly features contributed to the model's decisions and should not be interpreted as evidence of causality.

## Limitations

This project is an exploratory machine learning study and is not intended to be a production water-stress warning system.

Important limitations include:

- The target variable is engineered rather than based on independent ground-truth field measurements.
- Climate relationships may change over time.
- Spatial and temporal dependencies could be modeled more explicitly.
- The final model showed reduced recall when evaluated on future unseen data.

## Future Improvements

Possible extensions include:

- Validating the target against established drought or water-stress indicators
- Adding longer-term climate trends such as 6-month and 12-month features
- Improving spatial feature engineering
- Investigating temporal distribution shift
- Evaluating additional machine learning approaches such as gradient boosting
- Developing geographic visualizations of predicted water stress

## How to Run the Project

### 1. Clone the repository

Clone the repository and move into the project directory.

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the climate data

The raw ERA5 NetCDF climate dataset is not included in the repository.

Place `era5_lebanon.nc` inside the `data/` directory.

The expected data structure is:

```text
data/
├── boundaries/
│   └── LBN_ADM0.geojson
└── era5_lebanon.nc
```

The generated CSV datasets are excluded from Git because they can be recreated from the preprocessing pipeline.

### 4. Explore and preprocess the climate data

Run from the project folder:

```bash
python src/explore_data.py
```

### 5. Create the machine learning dataset and target

Run:

```bash
python src/prepare_target.py
```

This generates the processed machine learning dataset:

```text
data/lebanon_water_stress_ml.csv
```

### 6. Compare the three models

```bash
python src/compare_models.py
```

This trains Logistic Regression, the Decision Tree and a Random Forest on the same data and saves the validation comparison to `results/model_comparison.csv`.

### 7. Train and evaluate the final model

Run:

```bash
python src/train_model.py
```

The training script builds the temporal features (3-month averages are kept only when the three months are consecutive), tunes the Decision Tree using the training and validation periods, selects the best configuration based on Water Stress F1-score, and evaluates the selected model on the final 2025+ test period. The full tuning table is saved to `results/decision_tree_full_tuning_results.csv`.

## Project Structure

```text
lebanon-water-stress/
├── src/
│   ├── explore_data.py      load ERA5, clip to Lebanon, clean and convert units
│   ├── prepare_target.py    build the next-month water_stress target
│   ├── features.py          shared temporal features and time-based split
│   ├── compare_models.py    Logistic Regression vs Decision Tree vs Random Forest
│   └── train_model.py       Decision Tree tuning and the one final test
├── results/                 tuning tables and model comparison (CSV)
├── assets/                  figures used in this README
├── data/boundaries/         Lebanon country boundary (GeoJSON)
└── requirements.txt
```

## Data Sources

- **Climate:** ERA5 reanalysis from the [Copernicus Climate Data Store](https://cds.climate.copernicus.eu/), monthly data for the Lebanon area.
- **Boundary:** Lebanon country outline (ADM0) from [geoBoundaries](https://www.geoboundaries.org/).

---

[Sara Darwish](https://github.com/sara-darwishh) · Computer Engineering, Lebanese American University