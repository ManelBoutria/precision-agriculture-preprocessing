"""eda_outliers.py - Student 2, week 1: univariate statistics, plots and outliers.

Reads the SHARED cleaned dataset (data/data_clean.csv, indexed by row_id) and explores ONLY the development
rows listed in results/splits/dev_index.csv. The final test rows are never touched.

    python src/eda_outliers.py                      # from the project root
    python src/eda_outliers.py --data data/data_clean.csv --splits results/splits

Writes:
    results/Exploratory_Data_S2_*.csv   statistics, categorical summary, target distribution, outliers, feature list
    figures/numerical_hist.png, numerical_box.png, categorical_barplots.png
Exploration only: nothing learned here is applied to the data (clipping and scaling are fitted inside each CV
fold by compare_outliers.py).
"""
import argparse
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kurtosis, skew
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
SEED, TARGET = 42, "environmental_condition"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "src" else HERE

# Not sensor features: identifiers, time, target. (latitude / longitude are NOT in data_clean.csv: they live in
# data_metadata.csv; the group decided to drop them, see latlon_experiment.csv.)
EXCLUDE = ["row_id", "timestamp", "latitude", "longitude", TARGET]
# Irrigation columns reveal the target. They are already removed from data_clean.csv; the list is kept for the
# case where the script is run on the original file.
LEAK = ["irrigation_amount_l", "water_flow_rate_l_min"]
# Physical limits (domain knowledge). None = no limit.
LIMITS = {
    "air_temperature_c": (-50, 60), "soil_temperature_c": (-20, 70),
    "relative_humidity_pct": (0, 100), "soil_moisture_pct": (0, 100),
    "leaf_wetness_pct": (0, 100), "battery_level_pct": (0, 100),
    "soil_ph": (0, 14), "soil_ec_ds_m": (0, None),
    "nitrogen_mg_kg": (0, None), "phosphorus_mg_kg": (0, None), "potassium_mg_kg": (0, None),
    "atmospheric_pressure_hpa": (300, 1100), "solar_radiation_w_m2": (0, 1500),
    "light_intensity_lux": (0, 150000), "wind_speed_m_s": (0, 75),
    "wind_direction_deg": (0, 360), "rainfall_mm": (0, None),
    "co2_ppm": (250, 5000), "evapotranspiration_mm": (0, None),
    "irrigation_amount_l": (0, None), "water_flow_rate_l_min": (0, None),
    "signal_strength_dbm": (-120, 0),
}


def read_ids(path):
    t = pd.read_csv(path)
    return t["row_id"] if "row_id" in t.columns else (t["index"] if "index" in t.columns else t.iloc[:, 0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "data_clean.csv"))
    ap.add_argument("--splits", default=str(ROOT / "results" / "splits"))
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--figures", default=str(ROOT / "figures"))
    a = ap.parse_args()
    res, fig_dir = Path(a.results), Path(a.figures)
    res.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    # ---- 1. load + official development rows (row_id = original row position) ----
    df = pd.read_csv(a.data, parse_dates=["timestamp"])
    if "row_id" not in df.columns:                         # original file: row_id = row position
        df.insert(0, "row_id", np.arange(len(df)))
    assert len(df) == 15000, f"expected 15000 rows, found {len(df)} (do not reorder or filter the file)"
    df = df.set_index("row_id", drop=False)
    dev_ids = read_ids(Path(a.splits) / "dev_index.csv")
    test_ids = read_ids(Path(a.splits) / "test_index.csv")
    assert len(set(dev_ids) & set(test_ids)) == 0, "dev/test overlap!"
    dev = df.loc[dev_ids].copy()                           # ONLY this is explored
    print(f"Data file: {Path(a.data).name}")
    print(f"Development: {dev.shape} | locked test: {len(test_ids)} rows")
    print("Dev period:", dev.timestamp.min(), "->", dev.timestamp.max())

    # ---- 1b. quick audit numbers (dev) ----
    pd.DataFrame([
        dict(item="n_rows_dev", value=len(dev)), dict(item="n_cols", value=df.shape[1]),
        dict(item="n_missing_cells", value=int(dev.isna().sum().sum())),
        dict(item="n_full_duplicate_rows", value=int(dev.drop(columns=["row_id"]).duplicated().sum())),
        dict(item="n_duplicate_timestamps", value=int(dev.timestamp.duplicated().sum())),
        dict(item="dev_start", value=dev.timestamp.min()), dict(item="dev_end", value=dev.timestamp.max()),
    ]).to_csv(res / "Exploratory_Data_S2_audit.csv", index=False)

    num_cols = [c for c in dev.select_dtypes("number").columns if c not in EXCLUDE]
    cat_cols = [c for c in dev.select_dtypes(exclude="number").columns if c not in ["timestamp", TARGET]]

    # ---- 2. univariate stats + IQR + z-score + physical check + values stuck at the bounds ----
    rows = []
    for c in num_cols:
        x = dev[c].dropna()
        q1, med, q3 = x.quantile([.25, .5, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        iqr_n = int(((x < lo) | (x > hi)).sum())
        z_n = int((np.abs((x - x.mean()) / x.std()) > 3).sum()) if x.std() > 0 else 0
        phys = np.nan
        if c in LIMITS:
            p_lo, p_hi = LIMITS[c]
            bad = pd.Series(False, index=x.index)
            if p_lo is not None:
                bad |= x < p_lo
            if p_hi is not None:
                bad |= x > p_hi
            phys = int(bad.sum())
        rows.append(dict(
            feature=c, missing_pct=dev[c].isna().mean() * 100, mean=x.mean(), std=x.std(),
            min=x.min(), q1=q1, median=med, q3=q3, max=x.max(),
            skewness=skew(x), kurtosis_excess=kurtosis(x),
            iqr_lower=lo, iqr_upper=hi, iqr_outliers_n=iqr_n, iqr_outliers_pct=iqr_n / len(x) * 100,
            z3_outliers_n=z_n, z3_outliers_pct=z_n / len(x) * 100,
            physically_impossible_n=phys,
            n_at_min=int((x == x.min()).sum()), n_at_max=int((x == x.max()).sum()),
            n_zeros=int((x == 0).sum()), zero_pct=(x == 0).mean() * 100,
            at_bounds_pct=((x == x.min()) | (x == x.max())).mean() * 100))
    stats = pd.DataFrame(rows)

    def decide(r):
        if r.feature in LEAK:
            return "REMOVE (target leakage)"
        if r.physically_impossible_n and r.physically_impossible_n > 0:
            return "fix impossible values"
        if r.zero_pct > 50:
            return "no clipping (zero-inflated: IQR meaningless)"
        if r.iqr_outliers_pct < 1:
            return "no treatment needed"
        return "keep or light clipping"

    stats["suggested_action"] = stats.apply(decide, axis=1)
    stats.to_csv(res / "Exploratory_Data_S2_univariate.csv", index=False)

    cat = pd.DataFrame([dict(feature=c, n_modalities=dev[c].nunique(), missing_pct=dev[c].isna().mean() * 100,
                             most_frequent=dev[c].mode().iloc[0]) for c in cat_cols + [TARGET]])
    cat.to_csv(res / "Exploratory_Data_S2_categorical.csv", index=False)
    (dev[TARGET].value_counts().rename_axis("class").reset_index(name="count")
        .assign(pct=lambda d: d["count"] / d["count"].sum() * 100)
        .to_csv(res / "Exploratory_Data_S2_target_distribution.csv", index=False))

    # ---- 3. multivariate outliers: Isolation Forest + LOF (exploration only) ----
    multi_cols = [c for c in num_cols if c not in LEAK]
    Xs = StandardScaler().fit_transform(dev[multi_cols].fillna(dev[multi_cols].median()))
    dev["out_iforest"] = IsolationForest(contamination="auto", random_state=SEED).fit_predict(Xs) == -1
    dev["out_lof"] = LocalOutlierFactor(n_neighbors=20, contamination=0.01).fit_predict(Xs) == -1
    pd.DataFrame([
        dict(method="IsolationForest (contamination=auto)", n=int(dev.out_iforest.sum()), pct=dev.out_iforest.mean() * 100),
        dict(method="LOF (k=20, contamination=0.01 -> fixed 1%)", n=int(dev.out_lof.sum()), pct=dev.out_lof.mean() * 100),
    ]).to_csv(res / "Exploratory_Data_S2_multivariate_outliers.csv", index=False)
    by_class = dev.groupby(TARGET)[["out_iforest", "out_lof"]].mean() * 100
    by_class.to_csv(res / "Exploratory_Data_S2_outliers_by_class.csv")

    # ---- 4. plots ----
    def grid(n, ncols=4):
        nr = int(np.ceil(n / ncols))
        fig, ax = plt.subplots(nr, ncols, figsize=(4.2 * ncols, 3.2 * nr))
        return fig, np.atleast_1d(ax).ravel()

    for kind in ["hist", "box"]:
        fig, axes = grid(len(num_cols))
        for ax, c in zip(axes, num_cols):
            if kind == "hist":
                sns.histplot(dev[c], kde=True, ax=ax, color="teal")
            else:
                sns.boxplot(x=dev[c], ax=ax, color="orange")
            ax.set_title(c, fontsize=9)
            ax.set_xlabel("")
        for ax in axes[len(num_cols):]:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(fig_dir / f"numerical_{kind}.png", dpi=150)
        plt.close(fig)
    bars = cat_cols + [TARGET]
    fig, axes = grid(len(bars), 3)
    for ax, c in zip(axes, bars):
        dev[c].value_counts().plot(kind="bar", ax=ax, color="purple")
        ax.set_title(f"{c} ({dev[c].nunique()} modalities)", fontsize=9)
    for ax in axes[len(bars):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "categorical_barplots.png", dpi=150)
    plt.close(fig)

    # ---- 5. console summary ----
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(stats[["feature", "min", "max", "skewness", "iqr_outliers_pct", "z3_outliers_pct",
                 "physically_impossible_n"]].round(2).to_string(index=False))
    print(stats[["feature", "zero_pct", "suggested_action"]].round(1).to_string(index=False))
    print(cat.to_string(index=False))
    print(pd.read_csv(res / "Exploratory_Data_S2_multivariate_outliers.csv").to_string(index=False))
    print("\nOutliers % by class:\n", by_class.round(2))

    # ---- 6. feature list handed to the next step ----
    kept = [c for c in num_cols if c not in LEAK]
    pd.DataFrame({"numeric_features": kept}).to_csv(res / "Exploratory_Data_S2_feature_list.csv", index=False)
    print("\nNumeric features:", len(kept))


if __name__ == "__main__":
    main()