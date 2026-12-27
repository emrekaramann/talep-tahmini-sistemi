"""Temizleme kuralları, 1.096 günlük tam takvim ızgarası ve bayrak üretimi modülü."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.ingestion import INCLUDED_PRODUCTS, UNIT_WEIGHT_KG

DATE_START = "2020-01-01"
DATE_END = "2022-12-31"
EPSILON_NEG_THRESHOLD = -1e-12

MONTH_MAP: Dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

OUTPUT_COLUMNS: Tuple[str, ...] = (
    "date",
    "product_id",
    "demand_kg",
    "raw_demand_kg",
    "points_of_distribution",
    "returns_ratio",
    "is_holiday_closed",
    "was_negative_net_sales",
    "unit_weight_kg",
)


@dataclass
class CleaningSummary:
    """Temizleme adımlarının ürün bazlı sayısal özeti."""

    total_rows: int = 0
    per_product: Dict[str, Dict[str, object]] = field(default_factory=dict)


def _parse_dates(df: pd.DataFrame) -> pd.Series:
    month_num = df["Month"].astype(str).str.strip().str.lower().map(MONTH_MAP)
    day_num = pd.to_numeric(df["Day"], errors="coerce")
    year_num = pd.to_numeric(df["Year"], errors="coerce")
    return pd.to_datetime(
        {"year": year_num, "month": month_num, "day": day_num},
        errors="coerce",
    )


def build_clean_dataset(ingested_df: pd.DataFrame) -> Tuple[pd.DataFrame, CleaningSummary]:
    """
    Okunmuş ham veri çerçevesini standart 9 sütunlu, 5 ürün x 1.096 günlük
    kesintisiz zaman serisi veri setine dönüştürür.
    """
    df = ingested_df.copy()
    df["date"] = _parse_dates(df)

    if df["date"].isna().any():
        bad_count = int(df["date"].isna().sum())
        raise ValueError(f"Geçersiz veya ayrıştırılamayan tarih satırı tespit edildi: {bad_count}")

    full_calendar = pd.date_range(DATE_START, DATE_END, freq="D")
    product_frames: List[pd.DataFrame] = []
    summary = CleaningSummary()

    for product_id in INCLUDED_PRODUCTS.values():
        pdf = df.loc[df["product_id"] == product_id].copy()
        pdf = pdf.sort_values("date")

        if pdf["date"].duplicated().any():
            dup_cnt = int(pdf["date"].duplicated().sum())
            raise ValueError(f"{product_id} için yinelenen tarih tespit edildi: {dup_cnt}")

        # Tam 1.096 günlük takvim ızgarasına yerleştir
        grid = pdf.set_index("date").reindex(full_calendar)
        grid.index.name = "date"
        grid = grid.reset_index()

        raw_kg = grid["daily_unit_sales_kg"].astype(float)

        # Eksik tatil / kapalı gün tespiti (takvimde olmayan veya kg değeri NaN olan günler)
        holiday_closed_mask = raw_kg.isna()

        # IEEE-754 kayan nokta artığı (-1e-12 < x < 0.0) tespiti
        epsilon_mask = (~holiday_closed_mask) & (raw_kg < 0.0) & (raw_kg > EPSILON_NEG_THRESHOLD)

        # Gerçek negatif net satış tespiti (x <= -1e-12)
        real_neg_mask = (~holiday_closed_mask) & (raw_kg <= EPSILON_NEG_THRESHOLD)

        # Temizlenmiş demand_kg:
        # - eksik tatil günleri -> 0.0
        # - epsilon negatif artıkları -> 0.0 (was_negative_net_sales = 0)
        # - gerçek negatif satışlar -> 0.0'a kırp (was_negative_net_sales = 1)
        demand_kg = raw_kg.copy()
        demand_kg = demand_kg.mask(holiday_closed_mask, 0.0)
        demand_kg = demand_kg.mask(epsilon_mask, 0.0)
        demand_kg = demand_kg.mask(real_neg_mask, 0.0)

        # Kapalı tatil günlerinde POD NaN ise 0.0 olarak doldur
        pod = grid["points_of_distribution"].astype(float)
        pod = pod.mask(holiday_closed_mask & pod.isna(), 0.0)

        returns_ratio = grid["daily_unit_returns_kg"].astype(float)

        out = pd.DataFrame(
            {
                "date": grid["date"],
                "product_id": product_id,
                "demand_kg": demand_kg.astype(float),
                "raw_demand_kg": raw_kg.astype(float),
                "points_of_distribution": pod.astype(float),
                "returns_ratio": returns_ratio.astype(float),
                "is_holiday_closed": holiday_closed_mask.astype(int),
                "was_negative_net_sales": real_neg_mask.astype(int),
                "unit_weight_kg": float(UNIT_WEIGHT_KG[product_id]),
            }
        )
        out = out.loc[:, list(OUTPUT_COLUMNS)]
        product_frames.append(out)

        summary.per_product[product_id] = {
            "rows": int(len(out)),
            "observed_non_null_days": int((~holiday_closed_mask).sum()),
            "holiday_closed_days": int(holiday_closed_mask.sum()),
            "epsilon_rounded_days": int(epsilon_mask.sum()),
            "negative_clipped_days": int(real_neg_mask.sum()),
            "demand_kg_mean": round(float(out["demand_kg"].mean()), 2),
            "demand_kg_median": round(float(out["demand_kg"].median()), 2),
            "demand_kg_std": round(float(out["demand_kg"].std(ddof=1)), 2),
            "demand_kg_min": round(float(out["demand_kg"].min()), 4),
            "demand_kg_max": round(float(out["demand_kg"].max()), 2),
            "demand_kg_total": round(float(out["demand_kg"].sum()), 2),
            "pod_null_count": int(out["points_of_distribution"].isna().sum()),
            "returns_null_count": int(out["returns_ratio"].isna().sum()),
            "unit_weight_kg": float(UNIT_WEIGHT_KG[product_id]),
        }

    clean_df = pd.concat(product_frames, ignore_index=True)
    clean_df = clean_df.sort_values(["product_id", "date"]).reset_index(drop=True)
    summary.total_rows = int(len(clean_df))
    return clean_df, summary
