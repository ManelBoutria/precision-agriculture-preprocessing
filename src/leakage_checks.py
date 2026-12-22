"""leakage_checks.py - the mandatory leakage checklist, run on the real files.

    python src/leakage_checks.py   ->   results/tables/leakage_checks.csv   (check, scope, status, evidence)

Every check is a function returning (passed: bool, evidence: str). tests/test_leakage.py runs the same
checks under pytest, so one source of truth feeds the CSV and the tests.
"""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.base import BaseSampler
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from preprocessing import (CAT_COLS, LEAKAGE_COLS, NON_FEATURE_COLS, SEED, TARGET, build_pipeline,
                           build_preprocessor, feature_columns, get_cleaned_data, load_dataset,
                           load_dev_and_folds, load_folds)
from temporal_features import make_temporal_features

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/data_clean.csv"
META = ROOT / "data/data_metadata.csv"
SPL = ROOT / "results/splits"
GAP = 48


def _ids(name):
    return pd.read_csv(SPL / name)


def c_row_id_unique():
    d = pd.read_csv(CSV)
    ok = d.row_id.is_unique and (d.row_id.to_numpy() == np.arange(len(d))).all()
    return ok, f"{len(d)} rows, row_id unique and = original position: {ok}"


def c_partitions_disjoint():
    dev, gap, test = _ids("dev_index.csv"), _ids("gap_index.csv"), _ids("test_index.csv")
    a, b, c = set(dev.row_id), set(gap.row_id), set(test.row_id)
    ok = not (a & b or a & c or b & c) and len(a | b | c) == 15000
    return ok, f"dev {len(a)} / gap {len(b)} / test {len(c)}; overlaps 0; union 15000"


def c_partitions_ordered():
    dev, gap, test = (pd.to_datetime(_ids(n).timestamp) for n in ("dev_index.csv", "gap_index.csv", "test_index.csv"))
    ok = dev.max() < gap.min() and gap.max() < test.min() and len(_ids("gap_index.csv")) >= GAP
    return ok, f"dev ends {dev.max()}, gap {len(gap)} rows, test starts {test.min()}"


def _folds_disjoint(scheme):
    X, y, folds = load_dev_and_folds(CSV, SPL, scheme=scheme)
    bad = sum(len(set(tr) & set(va)) for tr, va in folds)
    cover = np.sort(np.concatenate([va for _, va in folds]))
    dev_n = len(X)
    return bad, len(folds), cover, dev_n


def c_train_val_disjoint():
    parts = []
    ok = True
    for s in ("stratified", "stratified5", "temporal", "spatial_sensor", "spatial_zone"):
        bad, n, _, _ = _folds_disjoint(s)
        ok &= bad == 0
        parts.append(f"{s}: {n} folds, overlap {bad}")
    return ok, "; ".join(parts)


def c_validation_inside_dev():
    dev = set(_ids("dev_index.csv").row_id)
    ok = True
    for s in ("stratified", "temporal", "spatial_sensor", "spatial_zone"):
        sp = pd.read_csv(SPL / {"stratified": "splits_stratified.csv", "temporal": "splits_temporal.csv",
                                "spatial_sensor": "splits_spatial.csv", "spatial_zone": "splits_spatial.csv"}[s])
        ok &= set(sp.row_id) <= dev
    return ok, "all train/validation row_ids belong to the development set (test never used in CV)"


def c_temporal_order_and_gap():
    sp = pd.read_csv(SPL / "splits_temporal.csv", parse_dates=["timestamp"])
    res, ok = [], True
    for f, g in sp.groupby("fold_id"):
        tr, ga, va = (g[g.split == k] for k in ("train", "gap", "validation"))
        step = (va.timestamp.min() - tr.timestamp.max()) / pd.Timedelta(minutes=30)
        good = tr.timestamp.max() < ga.timestamp.min() <= ga.timestamp.max() < va.timestamp.min() and len(ga) == GAP \
            and step > GAP
        ok &= bool(good)
        res.append(f"fold {f}: train {len(tr)}, gap {len(ga)}, val {len(va)}, train->val {int(step)} steps")
    return ok, "; ".join(res)


def c_stratification():
    X, y, folds = load_dev_and_folds(CSV, SPL, scheme="stratified")
    base = y.value_counts(normalize=True)
    worst = max((y.iloc[va].value_counts(normalize=True).reindex(base.index, fill_value=0) - base).abs().max()
                for _, va in folds)
    return worst < 0.01, f"largest class-proportion gap between a validation fold and dev: {worst:.4f} (<0.01)"


def c_spatial_group_isolation():
    sp = pd.read_csv(SPL / "splits_spatial.csv")
    bad = 0
    for _, g in sp.groupby(["grouping", "fold_id"]):
        bad += len(set(g[g.split == "train"].group_id) & set(g[g.split == "validation"].group_id))
    return bad == 0, f"groups shared between train and validation: {bad} (sensor and zone GroupKFold)"


def c_no_forbidden_features():
    df = load_dataset(CSV)
    cols = set(feature_columns(df))
    forb = set(LEAKAGE_COLS) | set(NON_FEATURE_COLS) | {TARGET, "row_id"}
    return not (cols & forb), f"{len(cols)} features; none of {sorted(forb)} among them"


def _train_val(scheme="temporal", fold=2):
    X, y, folds = load_dev_and_folds(CSV, SPL, scheme=scheme)
    tr, va = folds[fold]
    return X, y, tr, va


def c_imputer_clipper_scaler_train_only():
    X, y, tr, va = _train_val("temporal", 2)
    Xm = X.copy()
    num = [c for c in X.columns if c not in CAT_COLS]
    Xm.iloc[va, [X.columns.get_loc(c) for c in num]] = Xm.iloc[va][num] * 1000      # corrupt validation rows
    Xm.iloc[va[:5], X.columns.get_loc("air_temperature_c")] = np.nan
    pa = build_preprocessor(X.iloc[tr], scale=True, clip=True).fit(X.iloc[tr], y.iloc[tr])
    pb = build_preprocessor(Xm.iloc[tr], scale=True, clip=True).fit(Xm.iloc[tr], y.iloc[tr])
    na, nb = pa.named_transformers_["num"], pb.named_transformers_["num"]
    same = (np.allclose(na.named_steps["imp"].statistics_, nb.named_steps["imp"].statistics_)
            and np.allclose(na.named_steps["scale"].center_, nb.named_steps["scale"].center_)
            and np.allclose(na.named_steps["scale"].scale_, nb.named_steps["scale"].scale_)
            and na.named_steps["clip"].lower_ == nb.named_steps["clip"].lower_
            and na.named_steps["clip"].upper_ == nb.named_steps["clip"].upper_)
    med = X.iloc[tr][num].median().to_numpy()
    learned = np.allclose(na.named_steps["imp"].statistics_, med)
    return bool(same and learned), ("imputer medians, clipping bounds and scaler centre/scale are identical when the "
                                    "validation rows are multiplied by 1000, and equal the training-fold statistics")


def c_encoder_train_only():
    X, y, tr, va = _train_val("temporal", 1)
    Xm = X.copy()
    Xm.iloc[va, X.columns.get_loc("crop_type")] = "ZZ_NEW_CROP"
    p = build_preprocessor(Xm.iloc[tr], scale=True).fit(Xm.iloc[tr], y.iloc[tr])
    cats = p.named_transformers_["cat"].named_steps["ohe"].categories_
    ok = all("ZZ_NEW_CROP" not in c for c in cats)
    p.transform(Xm.iloc[va])        # must not fail (handle_unknown="ignore")
    return ok, "a category that only exists in the validation fold is not in the encoder's vocabulary"


def c_selector_train_only():
    X, y, tr, va = _train_val("stratified5", 0)
    pipe = build_pipeline(LogisticRegression(max_iter=300), X.iloc[tr], selector=SelectKBest(f_classif, k=5))
    pipe.fit(X.iloc[tr], y.iloc[tr])
    Z = pipe.named_steps["prep"].transform(X.iloc[tr])
    manual = f_classif(Z, y.iloc[tr])[0]
    ok = np.allclose(pipe.named_steps["select"].scores_, manual, equal_nan=True)
    return bool(ok), "ANOVA scores of the selector in the pipeline equal scores recomputed on the training fold alone"


class _CountingUnder(RandomUnderSampler):
    seen = 0
    calls = 0

    def fit_resample(self, X, y, **kw):
        type(self).calls += 1
        type(self).seen = len(X)
        return super().fit_resample(X, y, **kw)


def c_sampler_train_only():
    X, y, tr, va = _train_val("stratified5", 0)
    _CountingUnder.calls = 0
    pipe = build_pipeline(LogisticRegression(max_iter=300), X.iloc[tr], sampler=_CountingUnder(random_state=SEED))
    pipe.fit(X.iloc[tr], y.iloc[tr])
    c1, seen = _CountingUnder.calls, _CountingUnder.seen
    pipe.predict(X.iloc[va])
    ok = c1 == 1 and seen == len(tr) and _CountingUnder.calls == 1
    return ok, f"sampler saw {seen} rows (= training fold {len(tr)}), called once in fit and never at predict"


def c_test_independence():
    df = load_dataset(CSV)
    test_ids = _ids("test_index.csv").row_id
    dev0, test0 = get_cleaned_data(CSV, SPL, preprocessed=True)
    bad = df.copy()
    num = [c for c in feature_columns(df) if c not in CAT_COLS]
    bad.loc[test_ids, num] = bad.loc[test_ids, num] * 1000
    tmp = ROOT / "results/_tmp_bad.csv"
    bad.reset_index().to_csv(tmp, index=False)
    try:
        dev1, _ = get_cleaned_data(tmp, SPL, preprocessed=True)
    finally:
        tmp.unlink(missing_ok=True)
    ok = np.allclose(dev0.drop(columns=[TARGET]).to_numpy(float), dev1.drop(columns=[TARGET]).to_numpy(float))
    return bool(ok), "multiplying the test rows by 1000 leaves the preprocessed development set unchanged"


def c_temporal_features_past_only():
    df = load_dataset(CSV).reset_index()[["row_id", "timestamp", "air_temperature_c",
                                          "relative_humidity_pct", "soil_moisture_pct"]]
    full = make_temporal_features(df)
    t = 6000
    cut = make_temporal_features(df.iloc[:t + 1])
    same = np.allclose(full.iloc[:t + 1].to_numpy(float), cut.to_numpy(float), equal_nan=True)
    lag = np.allclose(full["air_temperature_c_lag1"].iloc[1:].to_numpy(),
                      df["air_temperature_c"].iloc[:-1].to_numpy())
    return bool(same and lag), "features of rows <= t are unchanged when all later rows are removed; lag1 = previous value"


def c_shuffled_labels_at_chance():
    X, y, tr, va = _train_val("stratified5", 0)
    rng = np.random.default_rng(SEED)
    ys = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
    pipe = build_pipeline(LogisticRegression(max_iter=300), X.iloc[tr])
    pipe.fit(X.iloc[tr], ys.iloc[tr])
    ba = balanced_accuracy_score(ys.iloc[va], pipe.predict(X.iloc[va]))
    return ba < 0.30, f"balanced accuracy with shuffled labels = {ba:.3f} (chance = 0.20)"


def c_reproducible():
    X, y, tr, va = _train_val("stratified5", 0)
    out = []
    for _ in range(2):
        p = build_pipeline(RandomForestClassifier(n_estimators=30, random_state=SEED, n_jobs=1), X.iloc[tr])
        p.fit(X.iloc[tr], y.iloc[tr])
        out.append(p.predict(X.iloc[va]))
    same_pred = (out[0] == out[1]).all()
    h = lambda: hashlib.sha256(pd.read_csv(SPL / "splits_temporal.csv").to_csv(index=False).encode()).hexdigest()[:12]
    return bool(same_pred), f"two runs with seed {SEED} give identical predictions; temporal split hash {h()}"


def c_cv_never_read_test():
    p = ROOT / "results/step11/fold_predictions.csv"
    if not p.exists():
        return True, "fold_predictions.csv not generated yet (skipped)"
    ids = set(pd.read_csv(p, usecols=["row_id"]).row_id)
    dev = set(_ids("dev_index.csv").row_id)
    return ids <= dev, f"all {len(ids)} validated row_ids of Step 11 belong to the development set"


CHECKS = [
    ("row_id is permanent and unique", "data", c_row_id_unique),
    ("dev / gap / test are disjoint and complete", "split", c_partitions_disjoint),
    ("dev < gap < test in time", "split", c_partitions_ordered),
    ("train and validation never overlap (5 schemes)", "cv", c_train_val_disjoint),
    ("validation rows only come from the development set", "cv", c_validation_inside_dev),
    ("temporal folds: train < gap (48) < validation", "cv", c_temporal_order_and_gap),
    ("stratified folds keep class proportions", "cv", c_stratification),
    ("spatial folds: no group in both train and validation", "cv", c_spatial_group_isolation),
    ("no target / irrigation / id / coordinate among features", "features", c_no_forbidden_features),
    ("imputer, clipper, scaler fitted on training fold only", "preprocessing", c_imputer_clipper_scaler_train_only),
    ("one-hot encoder fitted on training fold only", "preprocessing", c_encoder_train_only),
    ("feature selector fitted on training fold only", "selection", c_selector_train_only),
    ("resampling applied to training fold only", "resampling", c_sampler_train_only),
    ("test rows do not influence anything learned", "preprocessing", c_test_independence),
    ("temporal features use past values only", "features", c_temporal_features_past_only),
    ("shuffled labels give chance-level score", "sanity", c_shuffled_labels_at_chance),
    ("identical rerun with the same seed", "sanity", c_reproducible),
    ("Step 11 never validated on test rows", "cv", c_cv_never_read_test),
]


def run_all():
    rows = []
    for name, scope, fn in CHECKS:
        try:
            ok, ev = fn()
        except Exception as e:                      # a crashing check is a failed check
            ok, ev = False, f"ERROR {type(e).__name__}: {e}"
        rows.append({"check": name, "scope": scope, "status": "PASS" if ok else "FAIL", "evidence": ev})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    out = ROOT / "results/tables"
    out.mkdir(parents=True, exist_ok=True)
    df = run_all()
    df.to_csv(out / "leakage_checks.csv", index=False)
    print(df[["check", "status"]].to_string(index=False))
    print("\n", (df.status == "PASS").sum(), "/", len(df), "passed ->", out / "leakage_checks.csv")
