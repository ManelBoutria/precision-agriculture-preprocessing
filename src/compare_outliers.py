"""compare_outliers.py - Student 2: outlier handling (C4) and scaling (C3) experiments.

Question answered: does outlier treatment / feature scaling change classification performance?
One component is changed at a time with respect to the reference configuration C1
(Step 11.2 of the workflow). Everything learned from data (imputation, clipping bounds,
scaler statistics, encoder) is fitted INSIDE each fold on the training rows only.

Validation strategies (same folds as the whole group, taken from preprocessing.py / make_splits.py):
  stratified : 3 repetitions x 10 folds   (random reference, NOT a forecasting evaluation)
  temporal   : TimeSeriesSplit, 5 folds, expanding window, 48-row gap (24 h)
Spatial GroupKFold is not run: Student 3's diagnostics decide whether sensor / zone are reliable groups.

Probe models:  LogReg and KNN (scale-sensitive) + RandomForest (scale-invariant, so it runs unscaled).
Configurations (per model):
  C1_basic                 median imputation, no clipping, scaler = standard (LogReg/KNN) or none (RF)
  C4_<treatment>           C1 + clipping / winsorization of the columns (see TREATMENTS)
  C3_scaler_none / _robust C1 with another scaler (LogReg/KNN only)

HOW TO RUN (from any folder; expects <project>/data/ and <project>/results/splits/):
    python src/compare_outliers.py                      # everything (can take a while: RF x many folds)
    python src/compare_outliers.py --quick              # 3 stratified + 2 temporal folds, LogReg + RF
    python src/compare_outliers.py --strategies temporal --models LogReg,RandomForest
    python src/compare_outliers.py --predictions all    # save the predictions of every fold (large file)

Outputs (prefix outlier_scaling_):
  results/outlier_scaling_fold_metrics.csv        one row per fold x model x configuration
  results/outlier_scaling_compare_cv_results.csv  mean / std per model x configuration x strategy
  results/outlier_scaling_deltas.csv              paired delta vs C1 (practical threshold 0.02)
  results/outlier_scaling_fold_predictions.csv    row_id, y_true, y_pred, probabilities
  results/outlier_scaling_fold_preprocessing_report.csv  bounds / scaler statistics learned in every fold
  results/outlier_scaling_confusion_matrices.csv
  results/outlier_scaling_leakage_checks.csv
  figures/outlier_scaling_confusion_matrix.png, figures/outlier_scaling_cv_results_comparison.png
"""
import argparse
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["PYTHONWARNINGS"] = "ignore"        # also silences joblib worker processes
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from outliers_scaling import PHYSICAL_LIMITS, ZERO_INFLATED, OutlierClipper, get_scaler  # noqa: E402

SEED = 42
TARGET = "environmental_condition"
CAT_COLS = ["crop_type", "growth_stage", "sensor_status"]


def _pick(frame, *names):
    """First column name that exists (accepts old and new split file formats)."""
    for n in names:
        if n in frame.columns:
            return n
    raise KeyError(f"none of {names} in {list(frame.columns)}")


def _first_existing(folder, *names):
    for n in names:
        if (Path(folder) / n).is_file():
            return Path(folder) / n
    raise FileNotFoundError(f"none of {names} found in {folder}")


def load_dev_and_folds(csv_path, splits_dir):
    """X (development rows of data_clean.csv, indexed by row_id), y, and the stratified folds."""
    df = pd.read_csv(csv_path).set_index("row_id")
    dev = pd.read_csv(Path(splits_dir) / "dev_index.csv")
    dev_ids = dev[_pick(dev, "row_id", "index")]
    dev_df = df.loc[dev_ids]
    y = dev_df[TARGET]
    X = dev_df.drop(columns=[c for c in (TARGET, "timestamp") if c in dev_df.columns])
    sv = pd.read_csv(_first_existing(splits_dir, "splits_stratified.csv", "splits_validation.csv"))
    if "split" in sv.columns:                       # new format: train and validation rows are both stored
        sv = sv[sv["split"] == "validation"]
    rep, fold, rid = _pick(sv, "repeat_id", "repetition"), _pick(sv, "fold_id", "fold"), _pick(sv, "row_id", "index")
    folds = []
    for _, g in sv.groupby([rep, fold]):
        va = X.index.get_indexer(g[rid])
        folds.append((np.setdiff1d(np.arange(len(X)), va), va))
    return X, y, folds


def load_temporal_folds(X, splits_dir):
    """The 5 chronological folds (train / gap / validation); gap rows are in neither set."""
    ts = pd.read_csv(_first_existing(splits_dir, "splits_temporal.csv", "splits_temporel.csv"))
    part, rid, fold = _pick(ts, "split", "ensemble"), _pick(ts, "row_id", "index"), _pick(ts, "fold_id", "fold")
    folds = []
    for _, g in ts.groupby(fold):
        tr = X.index.get_indexer(g.loc[g[part] == "train", rid])
        va = X.index.get_indexer(g.loc[g[part].isin(["validation", "val"]), rid])
        assert (tr >= 0).all() and (va >= 0).all(), "row_id not found in the development set"
        folds.append((tr, va))
    return folds


# ============================== CONFIG (edit here only) ==============================
# Paths are relative to the PROJECT ROOT (the folder that contains src/, data/ and results/), so the script
# works from any working directory (inside src/ or at the root). Override with --csv / --splits / --results.
ROOT = HERE.parent if (HERE.parent / "data").is_dir() or HERE.name == "src" else Path.cwd()
CSV = str(ROOT / "data" / "data_clean.csv")
SPLITS = str(ROOT / "results" / "splits")
RESULTS = str(ROOT / "results")
FIGURES = str(ROOT / "figures")
N_FOLDS_PER_REP = 10                 # stratified folds are stored repetition after repetition
GAP = 48                             # rows between train and validation (24 h at 30 min), temporal CV
MIN_RELEVANT_DELTA = 0.02            # practical relevance threshold of the workflow
EXCLUDE_FEATURES = []                # e.g. ["latitude", "longitude"] once the group decides
NEVER_CLIP = list(ZERO_INFLATED) + ["latitude", "longitude"]   # zero-inflated + coordinates
MODELS_ALL = ["LogReg", "KNN", "RandomForest"]
SCALE_SENSITIVE = {"LogReg", "KNN"}
# clipping treatments: cols = "all" (all numeric except NEVER_CLIP) or an explicit list
TREATMENTS = {
    "no_clipping":       None,
    "clip_wind_only":    dict(cols=["wind_speed_m_s"], method="iqr", phys=False),
    "clip_all_IQR":      dict(cols="all", method="iqr", phys=False),
    "clip_all_IQR_phys": dict(cols="all", method="iqr", phys=True),        # IQR bounds capped by physical limits
    "winsor_1_99":       dict(cols="all", method="percentile", phys=False),  # percentile winsorization
}
# =====================================================================================


# ----------------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------------
def make_model(name):
    if name == "LogReg":
        return LogisticRegression(max_iter=2000, random_state=SEED)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=5)
    if name == "RandomForest":
        return RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=1)
    raise ValueError(name)


def make_clipper(treatment, num_cols):
    spec = TREATMENTS[treatment]
    if spec is None:
        return None
    cols = [c for c in num_cols if c not in NEVER_CLIP] if spec["cols"] == "all" \
        else [c for c in spec["cols"] if c in num_cols]
    if not cols:
        return None
    return OutlierClipper(columns=cols, method=spec["method"], factor=1.5,
                          limits=PHYSICAL_LIMITS if spec["phys"] else None)


def build(model_name, X, treatment, scaler):
    """Pipeline: [impute -> clip -> scale] on numeric columns, [impute -> one-hot] on categories, model."""
    cat_cols = [c for c in CAT_COLS if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]
    num_steps = [("imp", SimpleImputer(strategy="median").set_output(transform="pandas"))]
    clipper = make_clipper(treatment, num_cols)
    if clipper is not None:
        num_steps.append(("clip", clipper))
    sc = get_scaler(scaler)
    if sc is not None:
        num_steps.append(("scale", sc))
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    prep = ColumnTransformer([("num", Pipeline(num_steps), num_cols), ("cat", cat, cat_cols)])
    return Pipeline([("prep", prep), ("model", make_model(model_name))])


def make_experiments(models):
    """(model, config name, treatment, scaler). One component changes at a time vs C1."""
    exps = []
    for m in models:
        ref_scaler = "standard" if m in SCALE_SENSITIVE else "none"
        exps.append((m, "C1_basic", "no_clipping", ref_scaler))
        for t in TREATMENTS:
            if t != "no_clipping":
                exps.append((m, f"C4_{t}", t, ref_scaler))
        if m in SCALE_SENSITIVE:
            for s in ("none", "robust"):
                exps.append((m, f"C3_scaler_{s}", "no_clipping", s))
    return exps


# ----------------------------------------------------------------------------------
# One fold
# ----------------------------------------------------------------------------------
def preprocessing_rows(pipe, Xtr, Xva, strategy, fold_id, treatment, scaler):
    """Statistics learned in this fold (training rows only): bounds, clipped counts, scaler centre/scale."""
    prep = pipe.named_steps["prep"]
    num = prep.named_transformers_["num"]
    num_cols = list(prep.transformers_[0][2])
    clip, scale = num.named_steps.get("clip"), num.named_steps.get("scale")
    rows = {c: dict(validation_strategy=strategy, fold_id=fold_id, outlier_treatment=treatment,
                    scaler=scaler, column=c) for c in num_cols}
    if clip is not None:
        for c in clip.lower_:
            lo, hi = clip.lower_[c], clip.upper_[c]
            xt, xv = Xtr[c], Xva[c]
            rows[c].update(lower_bound=lo, upper_bound=hi,
                           n_clipped_train=int(((xt < lo) | (xt > hi)).sum()),
                           n_clipped_val=int(((xv < lo) | (xv > hi)).sum()))
    if scale is not None:
        centre = getattr(scale, "center_", getattr(scale, "mean_", None))
        for c, ce, sc in zip(num_cols, centre, scale.scale_):
            rows[c].update(scaler_center=ce, scaler_scale=sc)
    return list(rows.values())


def run_fold(strategy, unit, fold_id, X, y, tr, va, experiments, classes, save_pred):
    Xtr, ytr, Xva, yva = X.iloc[tr], y.iloc[tr], X.iloc[va], y.iloc[va]
    repeat_id = unit if strategy == "stratified" else None
    metrics, preds, reports, cms, seen = [], [], [], [], set()
    for model_name, config, treatment, scaler in experiments:
        pipe = build(model_name, X, treatment, scaler)
        t0 = time.perf_counter()
        pipe.fit(Xtr, ytr)                          # everything is learned on the training rows only
        fit_t = time.perf_counter() - t0
        t0 = time.perf_counter()
        pred = pipe.predict(Xva)
        inf_t = time.perf_counter() - t0
        proba = pipe.predict_proba(Xva)

        P, R, F, _ = precision_recall_fscore_support(yva, pred, labels=classes, zero_division=0)
        row = dict(validation_strategy=strategy, repeat_id=repeat_id, fold_id=fold_id, unit=unit,
                   model_name=model_name, preprocessing_config=config, outlier_treatment=treatment,
                   scaler=scaler, n_train=len(tr), n_val=len(va),
                   accuracy=accuracy_score(yva, pred),
                   macro_f1=f1_score(yva, pred, average="macro", labels=classes, zero_division=0),
                   weighted_f1=f1_score(yva, pred, average="weighted", labels=classes, zero_division=0),
                   balanced_accuracy=balanced_accuracy_score(yva, pred),
                   train_time_s=fit_t, inference_time_s=inf_t)
        n_iter = getattr(pipe.named_steps["model"], "n_iter_", None)
        row["converged"] = bool(np.max(n_iter) < pipe.named_steps["model"].max_iter) if n_iter is not None else None
        for c, p, r, f in zip(classes, P, R, F):
            row[f"precision_{c}"], row[f"recall_{c}"], row[f"f1_{c}"] = p, r, f
        metrics.append(row)

        cms.append(dict(validation_strategy=strategy, model_name=model_name, preprocessing_config=config,
                        cm=confusion_matrix(yva, pred, labels=classes)))
        key = (treatment, scaler)                   # the learned statistics do not depend on the model
        if key not in seen:
            seen.add(key)
            reports += preprocessing_rows(pipe, Xtr, Xva, strategy, fold_id, treatment, scaler)
        if save_pred:
            full = np.zeros((len(va), len(classes)))
            for j, c in enumerate(pipe.named_steps["model"].classes_):
                full[:, classes.index(c)] = proba[:, j]
            d = pd.DataFrame(full, columns=[f"proba_{c}" for c in classes])
            d.insert(0, "row_id", Xva.index.to_numpy())
            d.insert(1, "y_true", yva.to_numpy())
            d.insert(2, "y_pred", pred)
            d["validation_strategy"], d["fold_id"], d["repeat_id"] = strategy, fold_id, repeat_id
            d["model_name"], d["preprocessing_config"] = model_name, config
            preds.append(d.round({c: 4 for c in d.columns if c.startswith("proba_")}))
    return metrics, preds, reports, cms


# ----------------------------------------------------------------------------------
# Leakage checks (written to a CSV, one line per check)
# ----------------------------------------------------------------------------------
def leakage_checks(X, strat_folds, temp_folds, splits_dir):
    rows = []

    def add(check, ok, detail=""):
        rows.append(dict(check=check, expected="PASS", result="PASS" if ok else "FAIL", detail=detail))

    ids = X.index.to_numpy()
    for name, folds in (("stratified", strat_folds), ("temporal", temp_folds)):
        if not folds:
            continue
        ok = all(len(set(ids[tr]) & set(ids[va])) == 0 for tr, va in folds)
        add(f"{name}: no row_id in both train and validation (every fold)", ok, f"{len(folds)} folds")

    if strat_folds and len(strat_folds) % N_FOLDS_PER_REP == 0:      # skipped with --quick (incomplete repetitions)
        reps = [strat_folds[i:i + N_FOLDS_PER_REP] for i in range(0, len(strat_folds), N_FOLDS_PER_REP)]
        ok = all(np.array_equal(np.sort(np.concatenate([va for _, va in f])), np.arange(len(X)))
                 for f in reps)
        add("stratified: every development row is validated exactly once per repetition", ok,
            f"{len(reps)} repetitions")

    if temp_folds:
        ok_order = all(ids[tr].max() < ids[va].min() for tr, va in temp_folds)
        gaps = [int(ids[va].min() - ids[tr].max() - 1) for tr, va in temp_folds]
        add("temporal: training rows precede validation rows", ok_order)
        add(f"temporal: gap between train and validation >= {GAP} rows", min(gaps) >= GAP,
            f"gaps = {gaps}")

    test_file = Path(splits_dir) / "test_index.csv"
    if test_file.is_file():
        t = pd.read_csv(test_file)
        t = t["row_id"] if "row_id" in t.columns else (t["index"] if "index" in t.columns else t.iloc[:, 0])
        add("development and final test are disjoint", len(set(ids) & set(t)) == 0, f"{len(t)} test rows")

    # --- statistics are learned on the training rows only (first stratified fold, all treatments) ---
    folds = strat_folds or temp_folds
    if folds:
        tr, va = folds[0]
        y_dummy = pd.Series(0, index=X.index)
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        for treatment in [t for t in TREATMENTS if t != "no_clipping"]:
            pipe = build("LogReg", X, treatment, "standard")
            prep = pipe.named_steps["prep"].fit(Xtr, y_dummy.iloc[tr])
            num = prep.named_transformers_["num"]
            clip, scale, imp = num.named_steps["clip"], num.named_steps["scale"], num.named_steps["imp"]
            num_cols = list(prep.transformers_[0][2])
            tr_imp = imp.transform(Xtr[num_cols])
            ref = OutlierClipper(columns=list(clip.lower_), method=clip.method, factor=clip.factor,
                                 limits=clip.limits, quantiles=clip.quantiles).fit(tr_imp)
            same = all(np.isclose(clip.lower_[c], ref.lower_[c]) and np.isclose(clip.upper_[c], ref.upper_[c])
                       for c in clip.lower_)
            both = pd.concat([tr_imp, imp.transform(Xva[num_cols])])
            leaky = OutlierClipper(columns=list(clip.lower_), method=clip.method, factor=clip.factor,
                                   limits=clip.limits, quantiles=clip.quantiles).fit(both)
            n_diff = sum(not np.isclose(clip.lower_[c], leaky.lower_[c]) or
                         not np.isclose(clip.upper_[c], leaky.upper_[c]) for c in clip.lower_)
            add(f"{treatment}: clipping bounds come from the training rows only", same,
                f"if validation rows had leaked, the bounds of {n_diff}/{len(clip.lower_)} columns would change")
            add(f"{treatment}: zero-inflated / coordinate columns are not clipped",
                not (set(clip.lower_) & set(NEVER_CLIP)))
            mean_tr = tr_imp.mean().to_numpy()
            add(f"{treatment}: scaler statistics come from the (clipped) training rows only",
                np.allclose(scale.mean_, clip.transform(tr_imp).mean().to_numpy()))
            before = dict(clip.lower_), dict(clip.upper_), scale.mean_.copy()
            num.transform(Xva[num_cols])                    # applying must not change anything
            add(f"{treatment}: transforming validation rows does not refit the statistics",
                before[0] == clip.lower_ and before[1] == clip.upper_ and np.array_equal(before[2], scale.mean_))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------
# Aggregation, deltas, figures
# ----------------------------------------------------------------------------------
KEYS = ["validation_strategy", "model_name", "preprocessing_config", "outlier_treatment", "scaler"]
METRICS = ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy"]


def aggregate(fm):
    unit_means = fm.groupby(KEYS + ["unit"])[METRICS].mean().reset_index()
    rows = []
    for k, g in fm.groupby(KEYS):
        row = dict(zip(KEYS, k), n_folds=len(g), n_units=g["unit"].nunique())
        u = unit_means[(unit_means[KEYS] == pd.Series(k, index=KEYS)).all(axis=1)]
        for m in METRICS:
            row[f"{m}_mean"] = g[m].mean()
            row[f"{m}_std_folds"] = g[m].std(ddof=1)
            row[f"{m}_std_units"] = u[m].std(ddof=1) if len(u) > 1 else np.nan
        row["train_time_s_mean"] = g["train_time_s"].mean()
        row["inference_time_s_mean"] = g["inference_time_s"].mean()
        if g["converged"].notna().any():
            row["converged_pct"] = 100 * g["converged"].dropna().astype(bool).mean()
        rows.append(row)
    return pd.DataFrame(rows), unit_means


def deltas(unit_means):
    """Paired difference vs C1, unit by unit (repetition for stratified, fold for temporal)."""
    rows = []
    for (strategy, model), g in unit_means.groupby(["validation_strategy", "model_name"]):
        ref = g[g.preprocessing_config == "C1_basic"].set_index("unit")
        for cfg, h in g[g.preprocessing_config != "C1_basic"].groupby("preprocessing_config"):
            h = h.set_index("unit")
            d = (h["macro_f1"] - ref["macro_f1"]).dropna()
            db = (h["balanced_accuracy"] - ref["balanced_accuracy"]).dropna()
            rows.append(dict(validation_strategy=strategy, model_name=model, preprocessing_config=cfg,
                             reference="C1_basic", n_units=len(d),
                             delta_macro_f1_mean=d.mean(), delta_macro_f1_min=d.min(), delta_macro_f1_max=d.max(),
                             delta_balanced_accuracy_mean=db.mean(),
                             same_sign_in_all_units=bool((d > 0).all() or (d < 0).all()),
                             practically_relevant=abs(d.mean()) >= MIN_RELEVANT_DELTA))
    return pd.DataFrame(rows)


def plot_comparison(agg, path):
    strategies = list(agg["validation_strategy"].unique())
    fig, axes = plt.subplots(1, len(strategies), figsize=(7.5 * len(strategies), 5), squeeze=False)
    for ax, st in zip(axes[0], strategies):
        a = agg[agg.validation_strategy == st]
        configs = list(dict.fromkeys(a["preprocessing_config"]))
        models = list(dict.fromkeys(a["model_name"]))
        w = 0.8 / len(models)
        for j, m in enumerate(models):
            sub = a[a.model_name == m].set_index("preprocessing_config")
            xs = [i for i, c in enumerate(configs) if c in sub.index]
            ax.bar([x + j * w for x in xs], [sub.loc[configs[x], "macro_f1_mean"] for x in xs], w,
                   yerr=[np.nan_to_num(sub.loc[configs[x], "macro_f1_std_folds"]) for x in xs],
                   capsize=2, label=m)
        ax.set_xticks([i + 0.4 - w / 2 for i in range(len(configs))])
        ax.set_xticklabels(configs, rotation=60, ha="right", fontsize=8)
        ax.set_ylabel("macro F1 (mean +/- std over folds)")
        ax.set_title(f"{st} validation")
        ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1.0))   # outside the bars
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusions(cm_df, classes, path):
    ref = cm_df[cm_df.preprocessing_config == "C1_basic"]
    strategies = list(ref["validation_strategy"].unique())
    models = list(ref["model_name"].unique())
    fig, axes = plt.subplots(len(strategies), len(models), figsize=(4.6 * len(models), 4.2 * len(strategies)),
                             squeeze=False)
    for i, st in enumerate(strategies):
        for j, m in enumerate(models):
            ax = axes[i][j]
            cm = ref[(ref.validation_strategy == st) & (ref.model_name == m)]
            cm = np.sum(list(cm["cm"]), axis=0).astype(float)
            norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
            for a in range(len(classes)):
                for b in range(len(classes)):
                    ax.text(b, a, f"{norm[a, b]:.2f}", ha="center", va="center",
                            color="white" if norm[a, b] > .5 else "black", fontsize=8)
            ax.set_xticks(range(len(classes)))
            ax.set_yticks(range(len(classes)))
            ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=7)
            ax.set_yticklabels(classes, fontsize=7)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true")
            ax.set_title(f"{m} - C1 - {st}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ----------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--splits", default=SPLITS)
    ap.add_argument("--results", default=RESULTS)
    ap.add_argument("--figures", default=FIGURES)
    ap.add_argument("--strategies", default="stratified,temporal")
    ap.add_argument("--models", default=",".join(MODELS_ALL))
    ap.add_argument("--predictions", choices=["none", "rep0", "all"], default="rep0",
                    help="rep0 = first repetition of the stratified CV + all temporal folds (default)")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true", help="3 stratified + 2 temporal folds, LogReg + RF")
    a = ap.parse_args()

    strategies = [s for s in a.strategies.split(",") if s]
    models = ["LogReg", "RandomForest"] if a.quick else [m for m in a.models.split(",") if m]
    res_dir, fig_dir = Path(a.results), Path(a.figures)
    res_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y, strat_folds = load_dev_and_folds(a.csv, a.splits)
    X = X.drop(columns=[c for c in EXCLUDE_FEATURES if c in X.columns])
    classes = sorted(y.unique())
    temp_folds = []
    if "temporal" in strategies:
        try:
            temp_folds = load_temporal_folds(X, a.splits)
        except FileNotFoundError as e:
            print(f"[WARNING] temporal folds not found ({e}): temporal validation skipped")
    if "stratified" not in strategies:
        strat_folds = []
    if a.quick:
        strat_folds, temp_folds = strat_folds[:3], temp_folds[:2]
    if strat_folds and not a.quick:
        assert len(strat_folds) % N_FOLDS_PER_REP == 0, "stratified folds must be 3 x 10"
    print(f"Dev set: {X.shape} | classes: {classes} | stratified folds: {len(strat_folds)} | "
          f"temporal folds: {len(temp_folds)} | models: {models}")

    checks = leakage_checks(X, strat_folds, temp_folds, a.splits)
    checks.to_csv(res_dir / "leakage_checks.csv", index=False)
    print(f"Leakage checks: {(checks.result == 'PASS').sum()} PASS, {(checks.result == 'FAIL').sum()} FAIL")
    if (checks.result == "FAIL").any():
        print(checks[checks.result == "FAIL"].to_string(index=False))

    experiments = make_experiments(models)
    jobs = []
    for i, (tr, va) in enumerate(strat_folds):
        rep, f = divmod(i, N_FOLDS_PER_REP)
        jobs.append(("stratified", rep, f, tr, va, a.predictions == "all" or (a.predictions == "rep0" and rep == 0)))
    for f, (tr, va) in enumerate(temp_folds):
        jobs.append(("temporal", f, f, tr, va, a.predictions != "none"))
    print(f"{len(jobs)} folds x {len(experiments)} experiments")

    t0 = time.time()
    out = Parallel(n_jobs=a.n_jobs)(delayed(run_fold)(st, u, f, X, y, tr, va, experiments, classes, sp)
                                    for st, u, f, tr, va, sp in jobs)
    print(f"Done in {time.time() - t0:.0f}s")

    fm = pd.DataFrame([r for o in out for r in o[0]])
    fm.to_csv(res_dir / "fold_metrics.csv", index=False)
    pr = [d for o in out for d in o[1]]
    if pr:
        pd.concat(pr).to_csv(res_dir / "fold_predictions.csv", index=False)
    pd.DataFrame([r for o in out for r in o[2]]).to_csv(
        res_dir / "fold_preprocessing_report.csv", index=False)

    cm_df = pd.DataFrame([c for o in out for c in o[3]])
    cm_sum = cm_df.groupby(["validation_strategy", "model_name", "preprocessing_config"])["cm"] \
        .apply(lambda s: np.sum(list(s), axis=0)).reset_index()
    flat = []
    for _, r in cm_sum.iterrows():
        for i, tc in enumerate(classes):
            flat.append(dict(validation_strategy=r.validation_strategy, model_name=r.model_name,
                             preprocessing_config=r.preprocessing_config, true_class=tc,
                             **{f"pred_{pc}": int(r.cm[i, j]) for j, pc in enumerate(classes)}))
    pd.DataFrame(flat).to_csv(res_dir / "confusion_matrices.csv", index=False)

    agg, unit_means = aggregate(fm)
    agg.to_csv(res_dir / "compare_cv_results.csv", index=False)
    dl = deltas(unit_means)
    dl.to_csv(res_dir / "deltas_vs_C1.csv", index=False)
    plot_comparison(agg, fig_dir / "cv_results_comparison.png")
    plot_confusions(cm_df, classes, fig_dir / "confusion_matrix.png")

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    show = ["validation_strategy", "model_name", "preprocessing_config", "macro_f1_mean", "macro_f1_std_folds",
            "balanced_accuracy_mean", "train_time_s_mean"]
    print("\n=== Mean over folds ===")
    print(agg[show].round(4).to_string(index=False))
    print(f"\n=== Paired delta vs C1 (macro F1), practical threshold {MIN_RELEVANT_DELTA} ===")
    print(dl.round(4).to_string(index=False))
    if "converged_pct" in agg:
        bad = agg[agg["converged_pct"].notna() & (agg["converged_pct"] < 100)]
        if len(bad):
            print("\n[NOTE] LogisticRegression did not converge in some folds (max_iter=2000):")
            print(bad[["validation_strategy", "model_name", "preprocessing_config", "converged_pct"]]
                  .round(1).to_string(index=False))


if __name__ == "__main__":
    main()