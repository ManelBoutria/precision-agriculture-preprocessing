"""phase1_data_prep.py - Phase 1 of the workflow (initial data preparation, BEFORE cross-validation).

Builds, from the ORIGINAL dataset, the shared files that every student uses. Only documented,
deterministic (fixed) rules are applied: nothing is imputed, scaled, clipped, selected or resampled
here (all of that is learned inside each CV fold, see preprocessing.py).

    python src/phase1_data_prep.py                      # reads data/precision_agriculture_dataset.csv
    python src/phase1_data_prep.py --csv path/to/original.csv

Writes (data/):
    data_clean.csv          row_id, timestamp, target + retained RAW predictors (no leakage columns)
    data_metadata.csv       row_id + sensor_node_id, field_zone, latitude, longitude (audit metadata)
    cleaning_decisions.csv  one line per rule: action, reason, evidence (computed here), fixed / learned
    dataset_manifest.json   source file (sha256), counts, columns, target, row_id rule, frequency, versions
Writes (results/):
    class_distribution.csv  count and percentage of every target class
    data_quality_report.csv missing values, duplicates, data types, invalid values, timestamp checks

Exploratory_Data.csv is NOT written here: it comes from Student 1's eda_data.py (richer: outliers, VIF, leakage tests).
data_clean.csv and data_metadata.csv are the same files that Student 1's notebook (data-audit.ipynb, cell "Clean the
dataset") now writes; this script only adds the files that did not exist: cleaning_decisions, manifest, quality report,
class distribution.

row_id = 0-based row position in the ORIGINAL csv. It is the same number as the "index" used by
make_splits.py, so existing split files stay valid (just rename the column index -> row_id).
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_VERSION = "1.0"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else Path.cwd()
sys.path.insert(0, str(HERE))
try:
    from outliers_scaling import PHYSICAL_LIMITS, ZERO_INFLATED
except ImportError:                                   # the script also works alone
    PHYSICAL_LIMITS, ZERO_INFLATED = {}, ["rainfall_mm", "solar_radiation_w_m2", "light_intensity_lux"]

SOURCE_URL = "https://www.kaggle.com/datasets/colabsss/precision-agriculture-monitoring-dataset"
TARGET = "environmental_condition"
TIME_COL = "timestamp"
LEAKAGE_COLS = ["irrigation_status", "irrigation_amount_l", "water_flow_rate_l_min"]
METADATA_COLS = ["sensor_node_id", "field_zone", "latitude", "longitude"]
CAT_COLS = ["crop_type", "growth_stage", "sensor_status"]
STEP = pd.Timedelta(minutes=30)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(ROOT / "data" / "precision_agriculture_dataset.csv"))
    ap.add_argument("--out-data", default=str(ROOT / "data"))
    ap.add_argument("--out-results", default=str(ROOT / "results"))
    a = ap.parse_args()
    src = Path(a.csv)
    out_d, out_r = Path(a.out_data), Path(a.out_results)
    out_d.mkdir(parents=True, exist_ok=True)
    out_r.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------------- 1. load, row_id
    raw = pd.read_csv(src)
    assert "row_id" not in raw.columns, "the source already has a row_id column"
    assert TARGET in raw.columns and TIME_COL in raw.columns, "target / timestamp column missing"
    n = len(raw)
    df = raw.copy()
    df.insert(0, "row_id", np.arange(n))
    ts = pd.to_datetime(df[TIME_COL], errors="coerce")
    num_cols_all = [c for c in raw.select_dtypes("number").columns]

    # ---------------------------------------------------------------- 2. audit numbers (evidence)
    ev = {}
    ev["dup_rows"] = int(raw.duplicated().sum())
    key = [c for c in (TIME_COL, "sensor_node_id", "field_zone") if c in raw.columns]
    ev["dup_keys"] = int(raw.duplicated(subset=key).sum())
    ev["dup_ts"] = int(ts.duplicated().sum())
    ev["missing_cells"] = int(raw.isna().sum().sum())
    ev["nat"] = int(ts.isna().sum())
    ev["monotonic"] = bool(ts.is_monotonic_increasing)
    d = ts.diff().dropna()
    ev["n_30min"] = int((d == STEP).sum())
    ev["n_other_step"] = int((d != STEP).sum())
    ev["missing_intervals"] = int(((d[d > STEP] / STEP) - 1).sum())
    ev["expected_rows"] = int((ts.max() - ts.min()) / STEP) + 1
    ev["regular"] = ev["n_other_step"] == 0 and ev["dup_ts"] == 0

    # leakage evidence (irrigation vs target)
    on = raw["irrigation_status"] == "On" if "irrigation_status" in raw else pd.Series(False, index=raw.index)
    dry = raw[TARGET] == "Dry_Stress"
    ev["on_rows"], ev["dry_rows"] = int(on.sum()), int(dry.sum())
    ev["on_and_dry"] = int((on & dry).sum())
    ev["amount_nonzero_when_off"] = int(((raw.get("irrigation_amount_l", 0) != 0) & ~on).sum())
    ev["flow_nonzero_when_off"] = int(((raw.get("water_flow_rate_l_min", 0) != 0) & ~on).sum())
    ev["amount_zero_when_on"] = int(((raw.get("irrigation_amount_l", 1) == 0) & on).sum())

    # spatial metadata evidence
    sn, fz = "sensor_node_id", "field_zone"
    if sn in raw and fz in raw:
        ev["n_sensors"], ev["n_zones"] = int(raw[sn].nunique()), int(raw[fz].nunique())
        zps = raw.groupby(sn)[fz].nunique()
        ev["zones_per_sensor_min"], ev["zones_per_sensor_max"] = int(zps.min()), int(zps.max())
    if {"latitude", "longitude"} <= set(raw.columns):
        ev["n_coord_pairs"] = int(raw[["latitude", "longitude"]].drop_duplicates().shape[0])
        if sn in raw:
            ev["coord_pairs_per_sensor_median"] = float(
                raw.groupby(sn)[["latitude", "longitude"]].apply(lambda g: len(g.drop_duplicates())).median())

    # invalid values (physical limits)
    invalid = {}
    for c, (lo, hi) in PHYSICAL_LIMITS.items():
        if c in raw.columns:
            bad = pd.Series(False, index=raw.index)
            if lo is not None:
                bad |= raw[c] < lo
            if hi is not None:
                bad |= raw[c] > hi
            invalid[c] = int(bad.sum())
    ev["invalid_total"] = int(sum(invalid.values()))

    # zero-inflated evidence
    zi = {c: (float((raw[c] == 0).mean() * 100), float(raw[c].quantile(.75) - raw[c].quantile(.25)))
          for c in ZERO_INFLATED if c in raw.columns}

    # class balance
    cnt = raw[TARGET].value_counts()
    ratio = float(cnt.max() / cnt.min())

    # ---------------------------------------------------------------- 3. data_clean / data_metadata
    drop_now = [c for c in LEAKAGE_COLS if c in df.columns]
    meta_cols = [c for c in METADATA_COLS if c in df.columns]
    predictors = [c for c in raw.columns if c not in drop_now + meta_cols + [TIME_COL, TARGET]]
    clean = df[["row_id", TIME_COL, TARGET] + predictors].copy()
    meta = df[["row_id"] + meta_cols].copy()
    clean.to_csv(out_d / "data_clean.csv", index=False, encoding="utf-8")
    meta.to_csv(out_d / "data_metadata.csv", index=False, encoding="utf-8")

    # ---------------------------------------------------------------- 5. class_distribution.csv
    cd = pd.DataFrame({"class": cnt.index, "count": cnt.values,
                       "percentage": (100 * cnt / cnt.sum()).round(2).values})
    cd["ratio_majority_to_class"] = (cnt.max() / cnt).round(2).values
    cd["is_majority"] = cd["count"] == cnt.max()
    cd.to_csv(out_r / "class_distribution.csv", index=False, encoding="utf-8")

    # ---------------------------------------------------------------- 6. data_quality_report.csv
    q = []

    def add(scope, item, value, status="INFO", detail=""):
        q.append(dict(scope=scope, item=item, value=value, status=status, detail=detail))

    ok = lambda cond: "OK" if cond else "WARNING"
    add("dataset", "n_rows", n)
    add("dataset", "n_columns (source)", raw.shape[1])
    add("dataset", "duplicated rows (all columns)", ev["dup_rows"], ok(ev["dup_rows"] == 0))
    add("dataset", f"duplicated keys {tuple(key)}", ev["dup_keys"], ok(ev["dup_keys"] == 0))
    add("dataset", "missing cells (total)", ev["missing_cells"], ok(ev["missing_cells"] == 0))
    add("dataset", "physically invalid values (total)", ev["invalid_total"], ok(ev["invalid_total"] == 0),
        "limits: PHYSICAL_LIMITS in outliers_scaling.py")
    add("timestamp", "unparseable timestamps", ev["nat"], ok(ev["nat"] == 0))
    add("timestamp", "rows in chronological order", ev["monotonic"], ok(ev["monotonic"]))
    add("timestamp", "duplicated timestamps", ev["dup_ts"], ok(ev["dup_ts"] == 0),
        "the dataset is one global series (one row per time step)")
    add("timestamp", "first / last timestamp", f"{ts.min()} / {ts.max()}")
    add("timestamp", "intervals equal to 30 min", ev["n_30min"])
    add("timestamp", "intervals different from 30 min", ev["n_other_step"], ok(ev["n_other_step"] == 0))
    add("timestamp", "missing intervals (gaps)", ev["missing_intervals"], ok(ev["missing_intervals"] == 0))
    add("timestamp", "expected rows if regular / observed", f"{ev['expected_rows']} / {n}",
        ok(ev["expected_rows"] == n))
    add("timestamp", "regular 30-min grid", ev["regular"], ok(ev["regular"]),
        "48 rows = 24 h is valid only if True")
    add("target", "classes", cnt.size, "INFO", ", ".join(f"{k}={v}" for k, v in cnt.items()))
    add("target", "imbalance ratio (majority:minority)", round(ratio, 2), "WARNING" if ratio > 3 else "OK",
        "project rule: rebalancing considered only if > 3:1")
    for c in raw.columns:
        s = raw[c]
        lo_hi = PHYSICAL_LIMITS.get(c)
        add("column", c, f"dtype={s.dtype}; missing={int(s.isna().sum())}; unique={int(s.nunique())}",
            ok(s.isna().sum() == 0 and invalid.get(c, 0) == 0),
            (f"invalid (outside {lo_hi})={invalid[c]}" if c in invalid else "") +
            (f"; modalities: {sorted(map(str, s.dropna().unique()))}" if s.dtype == object and s.nunique() <= 10 else ""))
    pd.DataFrame(q).to_csv(out_r / "data_quality_report.csv", index=False, encoding="utf-8")

    # ---------------------------------------------------------------- 7. cleaning_decisions.csv
    D = []

    def rule(rid, columns, action, reason, evidence, rtype, where):
        D.append(dict(rule_id=rid, columns_or_rows=columns, action=action, reason=reason, evidence=evidence,
                      rule_type=rtype, applied_in=where))

    lk = (f"irrigation_status == 'On' for {ev['on_rows']} rows, Dry_Stress for {ev['dry_rows']} rows, "
          f"{ev['on_and_dry']} rows are both (On <=> Dry_Stress)")
    rule("R01", "irrigation_status", "remove column", "encodes the target (target leakage)", lk,
         "fixed", "Phase 1 (data_clean.csv)")
    rule("R02", "irrigation_amount_l", "remove column",
         "non-zero only when irrigation is On, so it reveals the target",
         f"non-zero while Off: {ev['amount_nonzero_when_off']} rows; zero while On: {ev['amount_zero_when_on']} rows",
         "fixed", "Phase 1 (data_clean.csv)")
    rule("R03", "water_flow_rate_l_min", "remove column",
         "non-zero only when irrigation is On, so it reveals the target",
         f"non-zero while Off: {ev['flow_nonzero_when_off']} rows", "fixed", "Phase 1 (data_clean.csv)")
    if "n_sensors" in ev:
        sp = (f"{ev['n_sensors']} sensors, {ev['n_zones']} zones; zones per sensor: "
              f"{ev['zones_per_sensor_min']}-{ev['zones_per_sensor_max']}")
    else:
        sp = "sensor / zone columns not found"
    if "n_coord_pairs" in ev:
        sp += (f"; {ev['n_coord_pairs']} distinct (lat, lon) pairs for {n} rows, "
               f"median {ev.get('coord_pairs_per_sensor_median', float('nan')):.0f} per sensor")
    rule("R04", ", ".join(meta_cols), "move to data_metadata.csv (not predictors)",
         "identifiers / location metadata: sensor and zone labels are not reliable independent groups and "
         "coordinates change from record to record; kept for audit and for the spatial diagnostics only",
         sp, "fixed", "Phase 1 (data_metadata.csv)")
    rule("R05", "row_id", "create", "permanent identifier of every original observation",
         "row_id = 0-based row position in the original csv; unchanged by sorting / filtering / feature generation",
         "fixed", "Phase 1")
    rule("R06", "all rows", "no removal", "no duplicated observations",
         f"duplicated rows={ev['dup_rows']}; duplicated keys={ev['dup_keys']}; duplicated timestamps={ev['dup_ts']}",
         "fixed", "Phase 1")
    rule("R07", "all columns", "no imputation in data_clean.csv",
         "no missing values in the source; any imputer is fitted inside each fold if needed (e.g. lag features)",
         f"missing cells={ev['missing_cells']}", "learned", "Phase 4 (pipeline, per fold)")
    rule("R08", "numeric sensor columns", "no row removal",
         "no physically impossible value", f"invalid values={ev['invalid_total']} (limits: PHYSICAL_LIMITS)",
         "fixed", "Phase 1")
    rule("R09", "numeric sensor columns", "no clipping in data_clean.csv; no automatic deletion of extremes",
         "extreme values may be genuine stress events; thresholds are learned on the training fold only",
         "zero-inflated columns are never clipped (IQR = 0): " +
         "; ".join(f"{c}: {p:.1f}% zeros, IQR={i:.2f}" for c, (p, i) in zi.items()),
         "learned", "Phase 4 (OutlierClipper, per fold)")
    rule("R10", "numeric sensor columns", "no scaling in data_clean.csv",
         "scaler statistics are learned on the training fold only; applied to scale-sensitive models only",
         "see outlier_scaling_* result files", "learned", "Phase 4 (pipeline, per fold)")
    rule("R11", ", ".join(CAT_COLS), "kept as raw text in data_clean.csv",
         "< 10 modalities: one-hot encoder fitted on the training fold (handle_unknown='ignore')",
         "; ".join(f"{c}: {raw[c].nunique()} modalities" for c in CAT_COLS if c in raw), "learned",
         "Phase 4 (pipeline, per fold)")
    rule("R12", TIME_COL, "kept (not a predictor)", "used for chronological splits and temporal features",
         f"range {ts.min()} -> {ts.max()}; regular 30-min grid: {ev['regular']}", "fixed", "Phase 1")
    rule("R13", TARGET, "kept unchanged", "classification target",
         "; ".join(f"{k}={v}" for k, v in cnt.items()), "fixed", "Phase 1")
    rule("R14", "classes", "no resampling in data_clean.csv",
         "rebalancing is applied to training folds only", f"imbalance ratio {ratio:.2f}:1 (> 3:1)",
         "learned", "Phase 4 (imblearn pipeline, per fold)")
    pd.DataFrame(D).to_csv(out_d / "cleaning_decisions.csv", index=False, encoding="utf-8")

    # ---------------------------------------------------------------- 8. dataset_manifest.json
    manifest = dict(
        source=dict(filename=src.name, url=SOURCE_URL, sha256=sha256(src), size_bytes=src.stat().st_size),
        n_rows=n, n_columns_source=int(raw.shape[1]), columns_source=list(raw.columns),
        target=TARGET, classes=[str(k) for k in cnt.index],
        row_id=dict(definition="0-based row position in the original csv; same number as 'index' in "
                              "results/splits/*.csv; never changed by sorting, filtering or feature generation",
                    first=0, last=n - 1),
        timestamp=dict(column=TIME_COL, first=str(ts.min()), last=str(ts.max()), frequency="30min",
                       regular_grid=ev["regular"], n_missing_intervals=ev["missing_intervals"]),
        data_clean=dict(file="data_clean.csv", columns=list(clean.columns),
                        predictors=predictors, removed_leakage=drop_now),
        data_metadata=dict(file="data_metadata.csv", columns=list(meta.columns)),
        script=dict(name="phase1_data_prep.py", version=SCRIPT_VERSION),
        environment=dict(python=sys.version.split()[0], pandas=pd.__version__, numpy=np.__version__),
        generated_at=datetime.now().isoformat(timespec="seconds"),
        outputs={p.name: sha256(p) for p in [out_d / "data_clean.csv", out_d / "data_metadata.csv",
                                              out_d / "cleaning_decisions.csv",
                                              out_r / "class_distribution.csv",
                                              out_r / "data_quality_report.csv"]},
    )
    with open(out_d / "dataset_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # ---------------------------------------------------------------- summary
    print(f"source: {src.name} | rows={n} | columns={raw.shape[1]}")
    print(f"data_clean.csv: {clean.shape} | data_metadata.csv: {meta.shape}")
    print(f"removed (leakage): {drop_now} | moved to metadata: {meta_cols}")
    print(f"duplicates={ev['dup_rows']} | missing={ev['missing_cells']} | invalid={ev['invalid_total']} | "
          f"regular 30-min grid={ev['regular']} | imbalance={ratio:.2f}:1")
    print(f"written in {out_d} and {out_r}")


if __name__ == "__main__":
    main()
