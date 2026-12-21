"""cv_compare.py - Step 11: compare candidate models under 4 validation strategies x preprocessing configs.

Validation strategies (folds come from results/splits/, made by make_splits.py):
  stratified5     StratifiedKFold 5 folds, shuffled              (random-validation reference)
  temporal        TimeSeriesSplit 5 folds, 48-row (24 h) gap     (the realistic one)
  spatial_sensor  GroupKFold 5 by sensor_node_id                 (sensitivity analysis only, see spatial_group_decision.md)
  spatial_zone    GroupKFold 5 by field_zone                     (sensitivity analysis only)

Preprocessing configs (one component changed at a time, everything fitted INSIDE each training fold):
  C1_basic            median imputation + one-hot, no scaling, no clipping   (reference)
  C2_impute_*         median / mean / KNN imputation on data with 5 % artificial MCAR missing values
                      (the real data has 0 missing values, so this is a labelled STRESS TEST; same mask for all)
  C3_scale_*          + standard / robust scaling
  C4_clip_*           + IQR clipping (Student 2) / winsorization 1 %-99 %
  C5_temporal         + hour_sin, hour_cos, lag1, lag2, roll6_mean (past values only, Step 10)
  E6_shared           IQR clipping + robust scaling (the group's shared pipeline)

Outputs (results/step11/): fold_metrics.csv, fold_predictions.csv, compare_cv_results.csv,
confusion_matrix.png, cv_results_comparison.png.

    python src/cv_compare.py --quick     # smoke test (2 folds, small forest)
    python src/cv_compare.py             # full run
Models: --models logreg,rf[,svm,knn,tree]
The test set is never read here.
"""
import argparse
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from preprocessing import SEED, build_pipeline, load_dev_and_folds, mask_missing

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
STRATEGIES = ["stratified5", "temporal", "spatial_sensor", "spatial_zone"]
MISSING_RATE = 0.05


def get_models(names, quick):
    n_trees = 30 if quick else 100
    all_models = {
        "logreg": LogisticRegression(max_iter=1000, random_state=SEED),
        "rf": RandomForestClassifier(n_estimators=n_trees, n_jobs=2, random_state=SEED),
        "svm": LinearSVC(random_state=SEED),
        "knn": KNeighborsClassifier(n_neighbors=15, n_jobs=2),
        "tree": DecisionTreeClassifier(max_depth=8, random_state=SEED),
    }
    return {n: all_models[n] for n in names}


# name -> (component changed, build_pipeline kwargs, use missing mask, use temporal features)
CONFIGS = {
    "C1_basic":         ("reference",       dict(scale=False, clip=False, imputer="median"), False, False),
    "C2_impute_median": ("imputation",      dict(scale=False, clip=False, imputer="median"), True, False),
    "C2_impute_mean":   ("imputation",      dict(scale=False, clip=False, imputer="mean"), True, False),
    "C2_impute_knn":    ("imputation",      dict(scale=False, clip=False, imputer="knn"), True, False),
    "C3_scale_standard": ("scaling",        dict(scale=True, clip=False, scaler="standard"), False, False),
    "C3_scale_robust":  ("scaling",         dict(scale=True, clip=False, scaler="robust"), False, False),
    "C4_clip_iqr":      ("outliers",        dict(scale=False, clip=True, clip_method="iqr"), False, False),
    "C4_clip_winsor":   ("outliers",        dict(scale=False, clip=True, clip_method="winsor"), False, False),
    "C5_temporal":      ("feature engineering", dict(scale=False, clip=False), False, True),
    "C5_temporal_s3":   ("feature engineering", dict(scale=False, clip=False), False, True),   # S3's smaller feature set
    "E6_shared":        ("combined",        dict(scale=True, clip=True, scaler="robust", clip_method="iqr"), False, False),
}


def evaluate(pipe, Xtr, ytr, Xva, yva, classes):
    t0 = time.perf_counter()
    pipe.fit(Xtr, ytr)
    t_fit = time.perf_counter() - t0
    t0 = time.perf_counter()
    pred = pipe.predict(Xva)
    t_pred = time.perf_counter() - t0
    row = {"accuracy": accuracy_score(yva, pred),
           "macro_f1": f1_score(yva, pred, average="macro", zero_division=0),
           "weighted_f1": f1_score(yva, pred, average="weighted", zero_division=0),
           "balanced_accuracy": balanced_accuracy_score(yva, pred),
           "train_time_s": t_fit, "inference_time_s": t_pred, "n_train": len(Xtr), "n_val": len(Xva)}
    p, r, f, _ = precision_recall_fscore_support(yva, pred, labels=classes, zero_division=0)
    for c, pi, ri, fi in zip(classes, p, r, f):
        row[f"precision_{c}"], row[f"recall_{c}"], row[f"f1_{c}"] = pi, ri, fi
    return row, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--models", default="logreg,rf")
    ap.add_argument("--strategies", default=",".join(STRATEGIES))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--out", default=str(ROOT / "results/step11"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    csv, splits = ROOT / "data/data_clean.csv", ROOT / "results/splits"
    tfeat = ROOT / "data/temporal_features.csv"
    models = get_models(a.models.split(","), a.quick)

    X0, y0, _ = load_dev_and_folds(csv, splits, scheme="stratified5")
    classes = sorted(y0.unique())
    X_miss = mask_missing(X0, MISSING_RATE)                      # same mask for every config / fold
    X_tmp = load_dev_and_folds(csv, splits, temporal_features=tfeat, scheme="stratified5")[0]
    print(f"dev {X0.shape}, {len(classes)} classes; missing cells injected for C2: "
          f"{int(X_miss.isna().sum().sum())} ({MISSING_RATE:.0%})", flush=True)

    metrics, preds = [], []
    for strat in a.strategies.split(","):
        folds = load_dev_and_folds(csv, splits, scheme=strat)[2]
        if a.quick:
            folds = folds[:2]
        for cname in a.configs.split(","):
            comp, kw, use_mask, use_tmp = CONFIGS[cname]
            X = X_miss if use_mask else (X_tmp if use_tmp else X0)
            if cname == "C5_temporal_s3":      # hour + lag1/lag2 of air temperature and humidity only (S3's choice)
                keep = [c for c in X.columns if c in X0.columns or c.startswith("hour_") or
                        (("air_temperature_c" in c or "relative_humidity_pct" in c) and ("_lag" in c))]
                X = X[keep]
            for mname, model in models.items():
                t0 = time.perf_counter()
                for k, (tr, va) in enumerate(folds):
                    pipe = build_pipeline(clone(model), X.iloc[tr], **kw)
                    row, pred = evaluate(pipe, X.iloc[tr], y0.iloc[tr], X.iloc[va], y0.iloc[va], classes)
                    row.update(strategy=strat, config=cname, component=comp, model=mname, fold=k)
                    metrics.append(row)
                    preds.append(pd.DataFrame({"strategy": strat, "config": cname, "model": mname, "fold": k,
                                               "row_id": X.index[va], "y_true": y0.iloc[va].to_numpy(), "y_pred": pred}))
                m = [r["macro_f1"] for r in metrics[-len(folds):]]
                print(f"{strat:15s} {cname:18s} {mname:7s} macroF1 {np.mean(m):.3f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    fm = pd.DataFrame(metrics)
    lead = ["strategy", "config", "component", "model", "fold"]
    fm = fm[lead + [c for c in fm.columns if c not in lead]]
    fm.to_csv(out / "fold_metrics.csv", index=False)
    pd.concat(preds).to_csv(out / "fold_predictions.csv", index=False)

    keys = ["strategy", "config", "component", "model"]
    agg = {c: ["mean", "std"] for c in ["accuracy", "macro_f1", "weighted_f1", "balanced_accuracy",
                                         "train_time_s", "inference_time_s"]}
    for c in classes:
        agg[f"recall_{c}"] = ["mean"]
        agg[f"f1_{c}"] = ["mean"]
    res = fm.groupby(keys).agg(agg)
    res.columns = ["_".join(c) for c in res.columns]
    res = res.reset_index()
    base = res[res.config == "C1_basic"].set_index(["strategy", "model"])["macro_f1_mean"]
    res["delta_macro_f1_vs_C1"] = [r.macro_f1_mean - base.get((r.strategy, r.model), np.nan) for r in res.itertuples()]
    res.to_csv(out / "compare_cv_results.csv", index=False)

    plot_comparison(res, out / "cv_results_comparison.png")
    plot_confusion(pd.concat(preds), classes, out / "confusion_matrix.png")
    print("written to", out)


def plot_comparison(res, path):
    mods = sorted(res.model.unique())
    fig, axes = plt.subplots(1, len(mods), figsize=(7 * len(mods), 5.5), squeeze=False, sharey=True)
    strats = [s for s in STRATEGIES if s in set(res.strategy)]
    cols = ["#2d6a4f", "#e76f51", "#8d99ae", "#d4a373"]
    cfgs = list(dict.fromkeys(res.config))
    w = 0.8 / len(strats)
    for ax, m in zip(axes[0], mods):
        for i, s in enumerate(strats):
            d = res[(res.model == m) & (res.strategy == s)].set_index("config").reindex(cfgs)
            ax.bar(np.arange(len(cfgs)) + i * w, d.macro_f1_mean, w, yerr=d.macro_f1_std, color=cols[i % 4],
                   label=s, capsize=2)
        ax.set_xticks(np.arange(len(cfgs)) + w * (len(strats) - 1) / 2)
        ax.set_xticklabels(cfgs, rotation=60, ha="right", fontsize=8)
        ax.set_title(f"{m}: macro-F1 (mean ± std over folds)")
        ax.set_ylim(0.4, 1.02)
        ax.grid(axis="y", alpha=.3)
    axes[0][0].set_ylabel("macro-F1")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion(preds, classes, path):
    """Pooled validation predictions of the shared pipeline (E6 if present), one panel per model x strategy."""
    cfg = "E6_shared" if "E6_shared" in set(preds.config) else preds.config.iloc[0]
    d = preds[preds.config == cfg]
    mods = sorted(d.model.unique())
    strats = [s for s in ("stratified5", "temporal") if s in set(d.strategy)]
    fig, axes = plt.subplots(len(mods), len(strats), figsize=(5.2 * len(strats), 4.6 * len(mods)), squeeze=False)
    for i, m in enumerate(mods):
        for j, s in enumerate(strats):
            x = d[(d.model == m) & (d.strategy == s)]
            cm = confusion_matrix(x.y_true, x.y_pred, labels=classes, normalize="true")
            ax = axes[i][j]
            ax.imshow(cm, cmap="Greens", vmin=0, vmax=1)
            ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(len(classes)), classes, fontsize=8)
            for a_ in range(len(classes)):
                for b in range(len(classes)):
                    ax.text(b, a_, f"{cm[a_, b]:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if cm[a_, b] > .55 else "black")
            ax.set_title(f"{m} | {s} | {cfg}", fontsize=9)
            ax.set_xlabel("predicted")
            ax.set_ylabel("true (row-normalised = recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
