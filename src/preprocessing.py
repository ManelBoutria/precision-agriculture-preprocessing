"""preprocessing.py - leakage-free preprocessing pipeline and fold loaders (final assembly).

Pieces:
  - Student 1: fixed leakage columns, data_clean.csv, categorical branch (impute + one-hot)
  - Student 2: outliers_scaling.py (OutlierClipper, get_scaler)   [imported if present]
  - Student 3: splits (src/make_splits.py -> results/splits/), temporal features
  - Student 4: configurable pipeline (C1-C5), 4 validation strategies, final assembly

RULE: everything that LEARNS from data (imputer, clipping bounds, scaler, encoder, selector, sampler) lives
INSIDE the Pipeline, so it is fitted on the training fold only. Fixed rules (dropping the leakage columns) are
applied once, before.

Typical use:
    from preprocessing import load_dev_and_folds, build_pipeline
    X, y, folds = load_dev_and_folds("data/data_clean.csv", scheme="temporal")   # or stratified / stratified5 /
                                                                               # spatial_sensor / spatial_zone
    for train, val in folds:
        pipe = build_pipeline(model, X, scale=True, imputer="median", clip=False)
        pipe.fit(X.iloc[train], y.iloc[train]); pipe.predict(X.iloc[val])

Run as a script it writes the shared datasets for the other groups (needs results/splits/ from make_splits.py):
    python src/preprocessing.py   ->   data/cleaned/precision_agriculture_{cleaned,preprocessed}_{dev,test}.csv
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler, StandardScaler

try:                                   # Student 2's file
    from outliers_scaling import OutlierClipper, get_scaler, ZERO_INFLATED
    HAS_S2 = True
except ImportError:
    HAS_S2 = False
    ZERO_INFLATED = []

SEED = 42
TARGET = "environmental_condition"
ID_COL = "row_id"
DATA_CSV = "data/data_clean.csv"

# --- Fixed rules (decided by the group, NOT learned from data) -------------
LEAKAGE_COLS = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]
# soil_moisture_pct: pending the teacher's answer. If removed, add it above.

# Kept out of the features: identifiers, timestamp and unreliable coordinates (they live in data_metadata.csv).
NON_FEATURE_COLS = ["timestamp", "sensor_node_id", "field_zone", "latitude", "longitude"]

CAT_COLS = ["crop_type", "growth_stage", "sensor_status"]   # < 10 modalities: one-hot

FOLD_SCHEMES = ("stratified", "stratified5", "temporal", "spatial_sensor", "spatial_zone")


# ---------------------------------------------------------------------------
# Data and folds
# ---------------------------------------------------------------------------
def load_dataset(csv_path=DATA_CSV):
    """Read data_clean.csv (or the raw dataset) and index it by the permanent row_id."""
    df = pd.read_csv(csv_path)
    if ID_COL in df.columns:
        df = df.set_index(ID_COL)
    else:                                              # raw file: row_id = original row position
        df.index = pd.RangeIndex(len(df), name=ID_COL)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _read_ids(path):
    s = pd.read_csv(path)
    return s["row_id"] if "row_id" in s.columns else s["index"]      # "index" = old format of make_splits.py


def feature_columns(df):
    return [c for c in df.columns if c not in [TARGET] + LEAKAGE_COLS + NON_FEATURE_COLS]


def load_folds(X_dev, splits_dir="results/splits", scheme="stratified"):
    """(train_pos, val_pos) pairs, positions inside X_dev, for one validation strategy:

    stratified      10 folds x 3 repeats, class proportions preserved (30 evaluations)
    stratified5     StratifiedKFold with 5 folds (random-validation reference of Step 11)
    temporal        5 TimeSeriesSplit folds, expanding window, 24 h (48 rows) gap excluded
    spatial_sensor  GroupKFold(5) by sensor_node_id  (SENSITIVITY ANALYSIS: groups are not reliable sites)
    spatial_zone    GroupKFold(5) by field_zone      (SENSITIVITY ANALYSIS: groups are not reliable sites)
    """
    splits_dir = Path(splits_dir)
    pos = lambda ids: X_dev.index.get_indexer(ids)
    folds = []
    if scheme in ("stratified", "stratified5"):
        sp = pd.read_csv(splits_dir / ("splits_stratified.csv" if scheme == "stratified" else "splits_stratified5.csv"))
        for _, g in sp.groupby(["repeat_id", "fold_id"]):
            folds.append((pos(g.loc[g.split == "train", "row_id"]), pos(g.loc[g.split == "validation", "row_id"])))
    elif scheme == "temporal":
        sp = pd.read_csv(splits_dir / "splits_temporal.csv")
        for _, g in sp.groupby("fold_id"):
            folds.append((pos(g.loc[g.split == "train", "row_id"]), pos(g.loc[g.split == "validation", "row_id"])))
    elif scheme in ("spatial_sensor", "spatial_zone"):
        col = "sensor_node_id" if scheme == "spatial_sensor" else "field_zone"
        sp = pd.read_csv(splits_dir / "splits_spatial.csv")
        sp = sp[sp.grouping == col]
        for _, g in sp.groupby("fold_id"):
            folds.append((pos(g.loc[g.split == "train", "row_id"]), pos(g.loc[g.split == "validation", "row_id"])))
    else:
        raise ValueError(f"unknown scheme {scheme!r}; use one of {FOLD_SCHEMES}")
    for tr, va in folds:
        assert (tr >= 0).all() and (va >= 0).all(), "a row_id of the split file is not in the development set"
    return folds


def load_dev_and_folds(csv_path=DATA_CSV, splits_dir="results/splits", temporal_features=None, scheme="stratified"):
    """Return X_dev, y_dev and the folds of one validation strategy (default: the 30 stratified folds).

    X_dev / y_dev are indexed by row_id. The test set is NOT returned: use it only once, for the final
    evaluation. temporal_features: path of data/temporal_features.csv (Step 10), joined on row_id.
    """
    df = load_dataset(csv_path)
    dev_ids = _read_ids(Path(splits_dir) / "dev_index.csv")
    dev = df.loc[dev_ids]
    y_dev = dev[TARGET]
    X_dev = dev[feature_columns(dev)]
    if temporal_features is not None:
        feats = pd.read_csv(temporal_features, index_col=ID_COL)
        X_dev = X_dev.join(feats, how="left")
    return X_dev, y_dev, load_folds(X_dev, splits_dir, scheme)


def load_final_dev_and_folds(final_dev_csv="data/final_data_dev.csv", splits_dir="results/splits", scheme="stratified"):
    """Like load_dev_and_folds, but reads the dataset already cleaned, encoded and scaled by scale_outliers.py.

    Use build_pipeline(..., prepared=True) with it: the preprocessing is skipped (already done).
    CAUTION: the scaler and clipping bounds of this file were learned on ALL development rows, including the
    validation rows of every fold, so cross-validation scores are slightly optimistic. For unbiased comparisons
    use load_dev_and_folds + build_pipeline(prepared=False).
    """
    dev = pd.read_csv(final_dev_csv)
    dev_idx = _read_ids(Path(splits_dir) / "dev_index.csv")
    assert len(dev) == len(dev_idx), "final_data_dev.csv must have the same rows as dev_index.csv"
    dev.index = pd.Index(dev_idx.to_numpy(), name=ID_COL)
    y_dev = dev[TARGET]
    X_dev = dev.drop(columns=[TARGET, "split"] + NON_FEATURE_COLS, errors="ignore")
    return X_dev, y_dev, load_folds(X_dev, splits_dir, scheme)


def load_temporal_folds(X_dev, splits_dir="results/splits"):
    """The 5 TimeSeriesSplit folds (kept for the older scripts): train and validation, 24 h gap between them."""
    return load_folds(X_dev, splits_dir, "temporal")


def mask_missing(X, rate, seed=SEED):
    """Artificial MCAR missingness on the NUMERIC predictors (stress test of the imputation step, config C2).

    The mask does not depend on the labels or on the folds, so every configuration sees the same missing cells.
    """
    X = X.copy()
    rng = np.random.default_rng(seed)
    num = [c for c in X.columns if c not in CAT_COLS]
    m = rng.random((len(X), len(num))) < rate
    X[num] = X[num].astype(float).mask(m)
    return X


def get_cleaned_data(csv_path=DATA_CSV, splits_dir="results/splits", preprocessed=False,
                     scale=True, scaler="robust"):
    """Return (dev, test): the cleaned dataset, split as in make_splits.py (dev = first rows,
    test = last 20 %, the 48 rows = 24 h between them are in neither).

    preprocessed=False : only the fixed rules are applied (leakage columns and timestamp / sensor_node_id /
        field_zone / latitude / longitude removed). Values are untouched, nothing is learned from data, so it is
        leakage-free by construction.
    preprocessed=True  : the full preprocessing (impute, clip, scale, one-hot) FITTED ON THE DEVELOPMENT SET ONLY,
        then applied to dev and test. Use it for the final fit and the final test. Do NOT cross-validate on it
        (use build_pipeline for that).

    Both DataFrames keep the permanent row_id and the target column.
    """
    splits_dir = Path(splits_dir)
    df = load_dataset(csv_path)
    dev_ids = _read_ids(splits_dir / "dev_index.csv")
    test_ids = _read_ids(splits_dir / "test_index.csv")
    cols = [TARGET] + feature_columns(df)
    dev, test = df.loc[dev_ids, cols], df.loc[test_ids, cols]
    if not preprocessed:
        return dev.reset_index(), test.reset_index()

    X_dev, X_test = dev.drop(columns=[TARGET]), test.drop(columns=[TARGET])
    prep = build_preprocessor(X_dev, scale=scale, scaler=scaler).fit(X_dev, dev[TARGET])
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]
    out = []
    for X, part in ((X_dev, dev), (X_test, test)):
        arr = prep.transform(X)
        arr = arr.toarray() if hasattr(arr, "toarray") else arr
        res = pd.DataFrame(arr, columns=names, index=part.index)
        res[TARGET] = part[TARGET].to_numpy()
        out.append(res.reset_index())
    return out[0], out[1]


# ---------------------------------------------------------------------------
# Preprocessor
# ---------------------------------------------------------------------------
class Winsorizer(BaseEstimator, TransformerMixin):
    """Percentile capping (winsorization). fit() learns the lower/upper percentiles, transform() clips."""

    def __init__(self, columns, lower=0.01, upper=0.99):
        self.columns, self.lower, self.upper = columns, lower, upper

    def fit(self, X, y=None):
        self.lo_ = {c: X[c].quantile(self.lower) for c in self.columns}
        self.hi_ = {c: X[c].quantile(self.upper) for c in self.columns}
        return self

    def transform(self, X):
        out = X.copy()
        for c in self.columns:
            out[c] = out[c].clip(self.lo_[c], self.hi_[c])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


class _S2Clipper(BaseEstimator, TransformerMixin):
    """sklearn adapter around Student 2's OutlierClipper (IQR, factor 1.5)."""

    def __init__(self, columns, factor=1.5):
        self.columns, self.factor = columns, factor

    def fit(self, X, y=None):
        self.clip_ = OutlierClipper(columns=self.columns, method="iqr", factor=self.factor).fit(X)
        return self

    def transform(self, X):
        return self.clip_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features if input_features is not None else [], dtype=object)


def _imputer(kind):
    if kind == "median":
        return SimpleImputer(strategy="median")
    if kind == "mean":
        return SimpleImputer(strategy="mean")
    if kind == "knn":
        return KNNImputer(n_neighbors=5)
    raise ValueError(f"unknown imputer {kind!r} (median, mean, knn)")


def build_preprocessor(X, scale=True, clip=True, scaler="robust", prepared=False, imputer="median", clip_method="iqr"):
    """ColumnTransformer: numeric (impute -> [clip] -> [scale]) + categorical (impute -> one-hot).

    scale=True  : SVM, logistic regression, KNN, MLP;  scale=False (or scaler="none") : tree models
    clip        : True/False;  clip_method = "iqr" (Student 2's OutlierClipper, factor 1.5) or "winsor" (1 % / 99 %)
    imputer     : "median" (default), "mean" or "knn" (numeric columns; categories use the most frequent value)
    prepared=True : X is already cleaned, encoded and scaled (final_data): do nothing.
    """
    if prepared:
        return FunctionTransformer(feature_names_out="one-to-one")
    cat_cols = [c for c in CAT_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # keep a DataFrame after the imputer, because the clippers need column names
    num_steps = [("imp", _imputer(imputer).set_output(transform="pandas"))]
    if clip:
        # zero-inflated columns (rainfall...) are excluded: their IQR is 0, so clipping would flatten every real
        # rain event to 0 (decision from Student 2's week 1)
        clip_cols = [c for c in num_cols if c not in ZERO_INFLATED]
        if clip_method == "winsor":
            num_steps.append(("clip", Winsorizer(columns=clip_cols)))
        elif HAS_S2:
            num_steps.append(("clip", _S2Clipper(columns=clip_cols)))
        else:
            warnings.warn("outliers_scaling.py not found: outlier clipping skipped")
    if scale and scaler != "none":
        if HAS_S2:
            num_steps.append(("scale", get_scaler(scaler)))
        else:
            num_steps.append(("scale", RobustScaler() if scaler == "robust" else StandardScaler()))

    cat_branch = SkPipeline([("imp", SimpleImputer(strategy="most_frequent")),
                             ("ohe", OneHotEncoder(handle_unknown="ignore"))])

    return ColumnTransformer([("num", SkPipeline(num_steps), num_cols),
                              ("cat", cat_branch, cat_cols)])


def build_pipeline(model, X, scale=True, clip=True, scaler="robust",
                   selector=None, sampler=None, prepared=False, imputer="median", clip_method="iqr"):
    """Full pipeline: preprocess -> [selector] -> [sampler] -> model.

    The sampler (SMOTE, ADASYN, RandomUnderSampler) only acts during fit,
    so validation/test rows are never resampled.
    """
    steps = [("prep", build_preprocessor(X, scale, clip, scaler, prepared, imputer, clip_method))]
    if selector is not None:
        steps.append(("select", selector))
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("model", model))
    return Pipeline(steps)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Write the cleaned / preprocessed datasets")
    ap.add_argument("--csv", default=DATA_CSV)
    ap.add_argument("--splits", default="results/splits")
    ap.add_argument("--out", default="data/cleaned")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for kind, flag in (("cleaned", False), ("preprocessed", True)):
        dev, test = get_cleaned_data(a.csv, a.splits, preprocessed=flag)
        dev.to_csv(out / f"precision_agriculture_{kind}_dev.csv", index=False)
        test.to_csv(out / f"precision_agriculture_{kind}_test.csv", index=False)
        print(f"{kind}: dev {dev.shape}, test {test.shape}")
    print("written to", out)
