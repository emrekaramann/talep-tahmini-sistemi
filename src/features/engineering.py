"""
Sızıntısız (leakage-free) takvim, lag ve hareketli istatistik öznitelikleri.

Çok Adımlı Tahmin Stratejisi: Direct Horizon-Safe Forecasting
------------------------------------------------------------
Ufuk uzunluğu `horizon` (ör. 7, 14, 28 gün) için bir test penceresindeki [t0 + 1, ..., t0 + H]
tüm tarihlerde yalnızca t0 ve öncesinde bilinen verilerin kullanılması garanti edilir:
  - Takvim özellikleri (`dayofweek`, `month`, `dayofyear`, `is_weekend`, sin/cos döngüleri) ve
    bilinen resmi/kapalı tatil bayrağı (`is_holiday_closed`) geleceğe dönük bilinir.
  - `demand_kg`, `points_of_distribution` ve `returns_ratio` sütunlarından türetilen TÜM lag ve
    hareketli pencere (rolling) öznitelikleri en az `horizon` gün geriye kaydırılır (`shift >= horizon`).
  - Böylece test dönemindeki hiçbir gerçek gözlem (t0+1 .. t0+H) öznitelik matrisine sızmaz.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def get_lag_offsets(horizon: int) -> List[int]:
    """Ufuk uzunluğu `horizon` için sızıntısız (>= horizon) lag gecikmelerini döndürür."""
    if horizon < 1:
        raise ValueError(f"horizon >= 1 olmalıdır, verilen: {horizon}")
    base = [horizon, horizon + 7, horizon + 14, horizon + 21, horizon + 28]
    return sorted(set(base))


def build_features_for_product(
    product_df: pd.DataFrame,
    horizon: int,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Tek bir ürüne ait kronolojik günlük seri için sızıntısız öznitelik matrisi üretir.

    Parametreler
    ------------
    product_df : pd.DataFrame
        `date`, `demand_kg`, `points_of_distribution`, `returns_ratio`, `is_holiday_closed`
        sütunlarını içeren tek ürünlü zaman serisi.
    horizon : int
        Tahmin ufku (7, 14 veya 28). Tüm hedef/dışsal lag ve rolling özellikleri >= horizon
        gecikme ile hesaplanır.

    Döndürür
    --------
    (features_df, feature_cols)
    """
    df = product_df.sort_values("date").reset_index(drop=True).copy()
    dt = pd.to_datetime(df["date"])

    # 1. Geleceğe dönük bilinen takvim ve tatil özellikleri
    df["dayofweek"] = dt.dt.dayofweek.astype(float)
    df["month"] = dt.dt.month.astype(float)
    df["dayofyear"] = dt.dt.dayofyear.astype(float)
    df["is_weekend"] = (dt.dt.dayofweek >= 5).astype(float)
    df["dow_sin"] = np.sin(2.0 * np.pi * df["dayofweek"] / 7.0)
    df["dow_cos"] = np.cos(2.0 * np.pi * df["dayofweek"] / 7.0)
    df["month_sin"] = np.sin(2.0 * np.pi * (df["month"] - 1.0) / 12.0)
    df["month_cos"] = np.cos(2.0 * np.pi * (df["month"] - 1.0) / 12.0)
    df["doy_sin"] = np.sin(2.0 * np.pi * (df["dayofyear"] - 1.0) / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * (df["dayofyear"] - 1.0) / 365.25)
    df["holiday_flag"] = df["is_holiday_closed"].astype(float)

    feature_cols: List[str] = [
        "dayofweek",
        "month",
        "dayofyear",
        "is_weekend",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "doy_sin",
        "doy_cos",
        "holiday_flag",
    ]

    # 2. Hedef değişken (demand_kg) için sızıntısız lag ve rolling özellikleri (shift >= horizon)
    demand = df["demand_kg"].astype(float)
    lags = get_lag_offsets(horizon)
    for lag in lags:
        col = f"demand_lag_{lag}"
        df[col] = demand.shift(lag)
        feature_cols.append(col)

    shifted_demand = demand.shift(horizon)
    for win in (7, 14, 28):
        mean_col = f"demand_roll_mean_{win}"
        std_col = f"demand_roll_std_{win}"
        df[mean_col] = shifted_demand.rolling(window=win, min_periods=win).mean()
        df[std_col] = shifted_demand.rolling(window=win, min_periods=win).std(ddof=0)
        feature_cols.extend([mean_col, std_col])

    # 3. Dışsal değişkenler (points_of_distribution, returns_ratio) için shift >= horizon
    pod = df["points_of_distribution"].astype(float)
    shifted_pod = pod.shift(horizon)
    df[f"pod_lag_{horizon}"] = shifted_pod
    df["pod_roll_mean_7"] = shifted_pod.rolling(window=7, min_periods=7).mean()
    df["pod_roll_mean_28"] = shifted_pod.rolling(window=28, min_periods=28).mean()
    feature_cols.extend([f"pod_lag_{horizon}", "pod_roll_mean_7", "pod_roll_mean_28"])

    ret = df["returns_ratio"].astype(float)
    shifted_ret = ret.shift(horizon)
    df[f"returns_lag_{horizon}"] = shifted_ret
    df["returns_roll_mean_7"] = shifted_ret.rolling(window=7, min_periods=1).mean()
    df["returns_roll_mean_28"] = shifted_ret.rolling(window=28, min_periods=1).mean()
    feature_cols.extend([f"returns_lag_{horizon}", "returns_roll_mean_7", "returns_roll_mean_28"])

    return df, feature_cols
