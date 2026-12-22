"""temporal_features.py : features temporelles causales (étudiante 3).

Usage : python src/temporal_features.py chemin/vers/dataset.csv
Sorties : results/temporal_features.csv (global) et results/temporal_features_par_capteur.csv
Colonne d'index : row_id (position de la ligne dans le CSV d'origine, comme dans results/splits/).
Dans un code : from temporal_features import make_temporal_features

Choix justifiés par l'analyse temporelle (Exploratory_temporal.csv, calculée sur le dev) :
- hour_sin / hour_cos : cycle journalier net de la température (ACF).
- lag1 et lag2 de la température de l'air et de l'humidité relative : PACF fort aux lags 1-2.
- Rien pour les autres variables : pas de dépendance (Ljung-Box p > 0,05 ; CO2 p = 0,041 jugé fortuit).
Aucune feature n'utilise la cible ni le futur (shift positif uniquement).
Lags globaux (série triée par date) : recommandés, car les lags par capteur sont presque sans
information (corrélation lag 1 : 0,84 global contre 0,05 par capteur). Version par capteur fournie.
"""
import os
import sys

import numpy as np
import pandas as pd

COL_TEMPS = "timestamp"
LAG_VARIABLES = ["air_temperature_c", "relative_humidity_pct"]
LAGS = [1, 2]                       # en pas de 30 minutes
PAS = pd.Timedelta(minutes=30)


def charger(chemin):
    df = pd.read_csv(chemin)
    if "row_id" in df.columns:
        df = df.set_index("row_id")
    else:
        df.index = pd.RangeIndex(len(df), name="row_id")
    df[COL_TEMPS] = pd.to_datetime(df[COL_TEMPS])
    return df


def make_temporal_features(df, par_capteur=False):
    """Retourne un DataFrame avec uniquement les nouvelles colonnes (même index que df)."""
    assert df[COL_TEMPS].is_monotonic_increasing, "Données non triées par date"
    assert (df[COL_TEMPS].diff().dropna() == PAS).all(), "Pas de temps non régulier (30 min)"
    out = pd.DataFrame(index=df.index)
    heure = df[COL_TEMPS].dt.hour + df[COL_TEMPS].dt.minute / 60
    out["hour_sin"] = np.sin(2 * np.pi * heure / 24)
    out["hour_cos"] = np.cos(2 * np.pi * heure / 24)
    for var in LAG_VARIABLES:
        base = df.groupby("sensor_node_id")[var] if par_capteur else df[var]
        for k in LAGS:
            out[f"{var}_lag{k}"] = base.shift(k)       # passé uniquement
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage : python src/temporal_features.py chemin/vers/dataset.csv")
    df = charger(sys.argv[1])
    os.makedirs("results", exist_ok=True)
    make_temporal_features(df).to_csv("results/temporal_features.csv", encoding="utf-8")
    make_temporal_features(df, par_capteur=True).to_csv("results/temporal_features_par_capteur.csv", encoding="utf-8")
    print("Fichiers écrits : results/temporal_features.csv, results/temporal_features_par_capteur.csv")
