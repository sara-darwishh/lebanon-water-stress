# Lebanon Water Stress Detection

A machine learning project for detecting water stress across Lebanon using historical climate, soil, and geographic data.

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

Run:

```bash
python explore_data.py
```

### 5. Create the machine learning dataset and target

Run:

```bash
python prepare_target.py
```

This generates the processed machine learning dataset:

```text
data/lebanon_water_stress_ml.csv
```

### 6. Train and evaluate the final model

Run:

```bash
python train_model.py
```

The training script performs temporal feature engineering, tunes the Decision Tree using the training and validation periods, selects the best configuration based on Water Stress F1-score, and evaluates the selected model on the final 2025+ test period.