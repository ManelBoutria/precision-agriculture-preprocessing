# Precision agriculture monitoring: data preparation, preprocessing and model comparison

## What the project is about

Farm sensors (IoT nodes) record air and soil measurements every 30 minutes. The goal is to predict the **environmental condition** of the field from these measurements, a 5-class classification problem.

| Class | Rows | Share (all 15,000 rows) |
| --- | --- | --- |
| Optimal | 6,383 | 42.55% |
| Dry_Stress | 3,557 | 23.71% |
| Adverse | 3,361 | 22.41% |
| High_Humidity | 1,094 | 7.29% |
| Heat_Stress | 605 | 4.03% |

The imbalance ratio is 10.55 : 1, so we report **macro F1, balanced accuracy and per-class recall** rather than accuracy alone.

**Data:** [Precision agriculture monitoring dataset (Kaggle)](https://www.kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset), 15,000 rows x 32 columns, no missing values, no duplicates.

## Workflow

| Step | Work | Scripts |
| --- | --- | --- |
| 1 | Data exploration and fixed cleaning rules | `src/data-audit.ipynb`, `src/eda_data.py`, `src/phase1_data_prep.py` |
| 2 | Temporal analysis, temporal features, splits | `notebooks/time_series+stratified.ipynb`, `src/temporal_features.py`, `src/make_splits.py` |
| 3 | Outliers and leak-free scaling | `src/eda_outliers.py`, `src/outliers_scaling.py`, `src/compare_outliers.py`, `src/scale_outliers.py` |
| 4 | Pipeline, model comparison, selection, resampling, leakage checks | `src/preprocessing.py`, `src/cv_compare.py`, `src/feature_selection.py`, `src/resampling.py`, `src/leakage_checks.py` |

Correlation and dimensionality reduction are explored in `notebooks/04_correlation_dimred.ipynb` and `feature_analysis.py`.

## How to run

The raw dataset is **not stored in the repository**. Download it from Kaggle and save it as `data/precision_agriculture_dataset.csv`. Run everything from the project root.

```bash
pip install -r requirements.txt
python src/phase1_data_prep.py                                   # data/data_clean.csv, data/data_metadata.csv
python src/make_splits.py data/precision_agriculture_dataset.csv # results/splits/
python src/temporal_features.py data/precision_agriculture_dataset.csv
cp results/temporal_features.csv data/                           # cv_compare.py reads it from data/
python src/preprocessing.py                                      # data/cleaned/
python src/scale_outliers.py                                     # data/final_data*.csv
python src/compare_outliers.py
python src/cv_compare.py                                         # results/step11/  (--quick for a smoke test)
python src/feature_selection.py                                  # results/tables/
python src/resampling.py                                         # results/tables/ (several minutes)
python src/leakage_checks.py
python -m pytest test -v
```

## Splits

| Set | Rows | Use |
| --- | --- | --- |
| Development | first 11,952 (until 2024-09-05 23:30) | all analysis and tuning |
| Gap | 48 (24 h) | not used |
| Test | last 3,000 (from 2024-09-07 00:00) | one final evaluation only, not yet run |

Validation schemes on the development set (`results/splits/`, seed 42): stratified 10 folds x 3 (`splits_stratified.csv`), stratified 5 folds (`splits_stratified5.csv`), time-series 5 folds with a 48-row gap (`splits_temporal.csv`), and grouped by sensor or zone (`splits_spatial.csv`, sensitivity analysis only). Splits use the `row_id` of the original file, so do not reorder the CSV.

## Pipeline

1. Fixed rules, applied once: drop `irrigation_status`, `irrigation_amount_l`, `water_flow_rate_l_min` (they reveal the target). `timestamp`, `sensor_node_id`, `field_zone`, `latitude`, `longitude` are not features.
2. Fitted inside each training fold only: imputation, IQR clipping (never on rainfall, solar radiation, light), scaling, one-hot encoding. 23 predictors give 33 columns.
3. Optional, training fold only: feature selection and resampling.

```python
import sys; sys.path.append("src")
from preprocessing import load_dev_and_folds, build_pipeline
from sklearn.ensemble import RandomForestClassifier

X, y, folds = load_dev_and_folds("data/data_clean.csv")   # X: (11952, 23), 30 folds
for train, val in folds:
    pipe = build_pipeline(RandomForestClassifier(random_state=42), X, scale=False)
    pipe.fit(X.iloc[train], y.iloc[train])
    pred = pipe.predict(X.iloc[val])
```

Use `scale=True, scaler="standard"` for logistic regression, SVM, KNN and MLP (the code's default scaler is `"robust"`, but our experiments favour the standard one), and `scale=False` for tree models.

## Main findings

- **The target is close to a rule.** Dry_Stress is exactly `soil_moisture_pct <= 35`, and a depth-6 decision tree reaches macro F1 0.995. `soil_moisture_pct` is kept for now, pending the teacher's answer.
- **Time.** Regular 30-minute series, strong daily cycle, no significant class drift. Temporal features give no measurable gain.
- **Sensor and zone metadata are unreliable**, so spatial generalisation is not claimed.
- **Scaling decides logistic regression:** macro F1 0.533 without, 0.815 with StandardScaler (stratified). Random forest is unaffected (0.996).
- **Outlier clipping** has no measurable effect. **Imputation method** does not matter (tested with 5% artificial missing values).
- **Redundant features:** evapotranspiration, solar radiation and soil temperature (VIF). 5 to 6 features are enough for logistic regression.
- **Resampling:** SMOTE and ADASYN raise logistic regression balanced accuracy from 0.816 to 0.847 but not macro F1; random forest gains nothing.

The full story is in the project report (`Precision_Agriculture_Report.pdf`).

## Repository layout

```
DATA/        cleaned and preprocessed CSV copies (dev / test)
src/         pipeline and analysis scripts
notebooks/   temporal analysis; correlations and dimensionality reduction
results/     splits/ and result files
figures/     plots
test/        test_leakage.py (18 leakage and reproducibility checks)
```

The scripts write to `data/` (lower case), which is separate from the committed `DATA/` folder on Linux and macOS.
