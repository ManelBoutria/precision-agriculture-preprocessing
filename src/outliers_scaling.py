"""outliers_scaling.py - helpers used by preprocessing.py, scale_outliers.py and compare_outliers.py.

Provides:
  - ZERO_INFLATED          : columns that must NOT be clipped (IQR = 0, large values are real events)
  - PHYSICAL_LIMITS        : domain limits (fixed rule, NOT learned) used to cap the learned bounds
  - OutlierClipper         : scikit-learn compatible capping, learned on the training rows only
                             method="iqr"        -> [Q1 - f*IQR, Q3 + f*IQR]   (Tukey fences, clipping)
                             method="percentile" -> [q_low, q_high]            (winsorization, default 1%-99%)
  - get_scaler             : returns a scaler ("robust", "standard") or None
  - make_outlier_scaler_steps : list of Pipeline steps (clip + scale)

Backwards compatible: OutlierClipper(columns=..., method="iqr", factor=1.5) behaves exactly as before.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# Zero-inflated columns: their IQR is 0, so IQR clipping would destroy real large events.
ZERO_INFLATED = ["rainfall_mm", "solar_radiation_w_m2", "light_intensity_lux"]

# Physical limits (domain knowledge, fixed rule). None = no limit on that side.
# Same values as eda_outliers.py (week 1). Used to cap the learned bounds so that, for example,
# a wind speed lower bound can never be negative and a percentage upper bound never exceeds 100.
PHYSICAL_LIMITS = {
    "air_temperature_c": (-50, 60), "soil_temperature_c": (-20, 70),
    "relative_humidity_pct": (0, 100), "soil_moisture_pct": (0, 100),
    "leaf_wetness_pct": (0, 100), "battery_level_pct": (0, 100),
    "soil_ph": (0, 14), "soil_ec_ds_m": (0, None),
    "nitrogen_mg_kg": (0, None), "phosphorus_mg_kg": (0, None), "potassium_mg_kg": (0, None),
    "atmospheric_pressure_hpa": (300, 1100), "solar_radiation_w_m2": (0, 1500),
    "light_intensity_lux": (0, 150000), "wind_speed_m_s": (0, 75),
    "wind_direction_deg": (0, 360), "rainfall_mm": (0, None),
    "co2_ppm": (250, 5000), "evapotranspiration_mm": (0, None),
    "signal_strength_dbm": (-120, 0),
}


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Capping of extreme values. fit() learns bounds on the TRAINING rows, transform() clips.

    Parameters
    ----------
    columns : list of str or None
        Numeric columns to clip (None = all columns of X).
    method : {"iqr", "percentile"}
        "iqr"        : [Q1 - factor*IQR, Q3 + factor*IQR]  (Tukey fences)
        "percentile" : [quantiles[0], quantiles[1]]        (winsorization)
    factor : float
        IQR multiplier (default 1.5). Only used by method="iqr".
    limits : dict or None
        {column: (physical_min, physical_max)}. When given, the learned bounds are intersected
        with these limits: lower = max(lower, physical_min), upper = min(upper, physical_max).
    quantiles : tuple
        (low, high) quantiles for method="percentile".

    NOTE: parameters are stored AS IS in __init__ (no list(), float()...):
    scikit-learn's clone() requires it, otherwise Pipeline/ColumnTransformer raise errors.
    """

    def __init__(self, columns=None, method="iqr", factor=1.5, limits=None, quantiles=(0.01, 0.99)):
        self.columns = columns
        self.method = method
        self.factor = factor
        self.limits = limits
        self.quantiles = quantiles

    def _as_frame(self, X):
        if isinstance(X, pd.DataFrame):
            return X
        names = getattr(self, "feature_names_in_", None)
        return pd.DataFrame(np.asarray(X), columns=names)

    def fit(self, X, y=None):
        if self.method not in ("iqr", "percentile"):
            raise ValueError(f"unknown method: {self.method!r} (use 'iqr' or 'percentile')")
        X = self._as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        cols = list(self.columns) if self.columns is not None else list(X.columns)
        self.lower_, self.upper_ = {}, {}
        for c in cols:
            s = pd.to_numeric(X[c], errors="coerce").dropna()
            if s.empty:
                self.lower_[c], self.upper_[c] = -np.inf, np.inf
                continue
            if self.method == "iqr":
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                lo, hi = q1 - self.factor * iqr, q3 + self.factor * iqr
            else:
                lo, hi = s.quantile(self.quantiles[0]), s.quantile(self.quantiles[1])
            if self.limits and c in self.limits:
                p_lo, p_hi = self.limits[c]
                if p_lo is not None:
                    lo = max(lo, p_lo)
                if p_hi is not None:
                    hi = min(hi, p_hi)
            self.lower_[c], self.upper_[c] = lo, hi
        return self

    def transform(self, X):
        X = self._as_frame(X)
        out = X.copy()
        for c, lo in self.lower_.items():
            if c in out.columns:
                out[c] = out[c].clip(lower=lo, upper=self.upper_[c])
        return out

    def get_feature_names_out(self, input_features=None):
        if input_features is None:
            input_features = self.feature_names_in_
        return np.asarray(input_features, dtype=object)


def get_scaler(kind="robust"):
    """Return a scaler instance, or None for kind='none'.

    - "robust"   : median / IQR  (sklearn.preprocessing.RobustScaler)
    - "standard" : mean / std    (sklearn.preprocessing.StandardScaler)
    - "none"     : no scaling
    """
    kind = (kind or "none").lower()
    if kind == "none":
        return None
    from sklearn.preprocessing import RobustScaler, StandardScaler

    if kind == "robust":
        return RobustScaler()
    if kind == "standard":
        return StandardScaler()
    raise ValueError(f"unknown scaler: {kind!r} (use 'robust', 'standard' or 'none')")


def make_outlier_scaler_steps(do_scale, scaler_kind, clip_columns, method="iqr", limits=None):
    """Pipeline steps [("clip", ...), ("scale", ...)].

    do_scale     : bool, add a scaler step
    scaler_kind  : "standard" / "robust"
    clip_columns : list of columns to clip, or None / [] for no clipping
    method       : "iqr" (clipping) or "percentile" (winsorization)
    limits       : PHYSICAL_LIMITS to cap the learned bounds, or None
    """
    steps = []
    if clip_columns:
        steps.append(("clip", OutlierClipper(columns=list(clip_columns), method=method,
                                             factor=1.5, limits=limits)))
    if do_scale:
        sc = get_scaler(scaler_kind)
        if sc is not None:
            steps.append(("scale", sc))
    return steps
