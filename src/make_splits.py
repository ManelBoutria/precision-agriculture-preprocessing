"""make_splits.py : génère le test verrouillé et les plis, au format lu par preprocessing.py.

Usage : python src/make_splits.py chemin/vers/dataset.csv
Sorties (results/splits/) :
    dev_index.csv, test_index.csv, gap_index.csv       colonnes : row_id, timestamp
    splits_stratified.csv    10 plis x 3 répétitions   colonnes : repeat_id, fold_id, split, row_id
    splits_stratified5.csv   5 plis (référence)        mêmes colonnes
    splits_temporal.csv      TimeSeriesSplit, gap 24 h  colonnes : fold_id, split (train/gap/validation), row_id, timestamp
    splits_spatial.csv       groupes capteur / zone     colonnes : grouping, fold_id, split, row_id, group_id
    spatial_diagnostics.csv  fiabilité des métadonnées spatiales
split vaut "train" ou "validation". row_id = position de la ligne dans le CSV ORIGINAL.
"""
import os
import sys

import pandas as pd
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold,
                                     StratifiedKFold, TimeSeriesSplit)

SEED = 42             # graine globale du projet
FRACTION_TEST = 0.2   # 20 % des dernières lignes (chronologiques)
N_PLIS, N_REPETITIONS = 10, 3
N_PLIS_TEMPORELS = 5
N_PLIS_SPATIAUX = 5
GAP = 48              # 48 pas de 30 min = 24 h
CIBLE = "environmental_condition"
SORTIE = "results/splits"


def charger(chemin):
    df = pd.read_csv(chemin)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    assert df["timestamp"].is_monotonic_increasing, "Les données ne sont pas triées par date"
    df.index.name = "row_id"
    return df


def separer(df):
    """dev = premières lignes, gap de 24 h écarté, test = dernières lignes."""
    n_test = int(len(df) * FRACTION_TEST)
    return df.iloc[: len(df) - n_test - GAP], df.iloc[len(df) - n_test - GAP: len(df) - n_test], df.iloc[-n_test:]


def long(df_dev, paires, **extra):
    """Format long : une ligne par (pli, ensemble, row_id)."""
    lignes = []
    for cles, (tr, va) in paires:
        base = dict(zip(extra["noms"], cles if isinstance(cles, tuple) else (cles,)))
        lignes += [{**base, "split": "train", "row_id": r} for r in df_dev.index[tr]]
        lignes += [{**base, "split": "validation", "row_id": r} for r in df_dev.index[va]]
    return pd.DataFrame(lignes)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage : python src/make_splits.py chemin/vers/dataset.csv")
    os.makedirs(SORTIE, exist_ok=True)
    df = charger(sys.argv[1])
    dev, gap, test = separer(df)
    y = dev[CIBLE]
    for nom, part in [("dev", dev), ("test", test), ("gap", gap)]:
        pd.DataFrame({"row_id": part.index, "timestamp": part["timestamp"].to_numpy()}).to_csv(
            f"{SORTIE}/{nom}_index.csv", index=False)

    # Stratifié : 3 x 10 plis (mêmes plis que la version précédente : même graine)
    rskf = RepeatedStratifiedKFold(n_splits=N_PLIS, n_repeats=N_REPETITIONS, random_state=SEED)
    paires = [((i // N_PLIS, i % N_PLIS), s) for i, s in enumerate(rskf.split(dev, y))]
    long(dev, paires, noms=["repeat_id", "fold_id"]).to_csv(f"{SORTIE}/splits_stratified.csv", index=False)

    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    paires = [((0, i), s) for i, s in enumerate(skf.split(dev, y))]
    long(dev, paires, noms=["repeat_id", "fold_id"]).to_csv(f"{SORTIE}/splits_stratified5.csv", index=False)

    # Temporel : passé -> futur, gap de 24 h
    tscv = TimeSeriesSplit(N_PLIS_TEMPORELS, gap=GAP)
    paires = [(i, s) for i, s in enumerate(tscv.split(dev))]
    temporel = long(dev, paires, noms=["fold_id"])
    ecart = []                      # lignes du gap de chaque pli (écartées de train et de validation)
    for i, (tr, va) in paires:
        pos = range(tr.max() + 1, va.min())
        assert len(pos) == GAP, "gap inattendu"
        ecart += [{"fold_id": i, "split": "gap", "row_id": r} for r in dev.index[list(pos)]]
    temporel = pd.concat([temporel, pd.DataFrame(ecart)], ignore_index=True)
    temporel["timestamp"] = df.loc[temporel["row_id"], "timestamp"].to_numpy()
    temporel.to_csv(f"{SORTIE}/splits_temporal.csv", index=False)

    # Spatial : un groupe n'est jamais à la fois en train et en validation
    morceaux = []
    for col in ["sensor_node_id", "field_zone"]:
        sgkf = StratifiedGroupKFold(N_PLIS_SPATIAUX, shuffle=True, random_state=SEED)
        paires = []
        for i, (tr, va) in enumerate(sgkf.split(dev, y, dev[col])):
            assert not set(dev[col].iloc[tr]) & set(dev[col].iloc[va]), "Fuite de groupe"
            paires.append(((col, i), (tr, va)))
        morceau = long(dev, paires, noms=["grouping", "fold_id"])
        morceau["group_id"] = df.loc[morceau["row_id"], col].to_numpy()
        morceaux.append(morceau)
    pd.concat(morceaux).to_csv(f"{SORTIE}/splits_spatial.csv", index=False)

    # Diagnostic : les métadonnées spatiales sont-elles fiables ?
    diag = pd.DataFrame([
        {"metric": "n_sensors", "value": df["sensor_node_id"].nunique()},
        {"metric": "n_zones", "value": df["field_zone"].nunique()},
        {"metric": "mean_zones_per_sensor", "value": df.groupby("sensor_node_id")["field_zone"].nunique().mean()},
        {"metric": "mean_distinct_latitudes_per_sensor", "value": df.groupby("sensor_node_id")["latitude"].nunique().mean()},
        {"metric": "median_gap_hours_same_sensor",
         "value": df.groupby("sensor_node_id")["timestamp"].diff().median().total_seconds() / 3600}])
    diag.to_csv(f"{SORTIE}/spatial_diagnostics.csv", index=False)

    assert not set(dev.index) & set(test.index), "Fuite : dev et test se chevauchent"
    print(f"Dev : {len(dev)} | gap : {len(gap)} | test : {len(test)}")
    print(f"Fichiers écrits dans {SORTIE}/")
