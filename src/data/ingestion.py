"""Ham Excel dosyalarını salt-okunur okuma ve şema düzeltme modülü."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def _resolve_default_raw_dir() -> Path:
    env_dir = os.environ.get("RAW_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    sibling_test = Path(__file__).resolve().parents[3] / "test"
    if sibling_test.exists():
        return sibling_test
    return Path(__file__).resolve().parents[2] / "data" / "raw"


DEFAULT_RAW_DIR = _resolve_default_raw_dir()

INCLUDED_PRODUCTS: Dict[str, str] = {
    "product 1": "product_1",
    "product 2": "product_2",
    "product 3": "product_3",
    "product 5": "product_5",
    "product 7": "product_7",
}

EXCLUDED_PRODUCTS: Dict[str, str] = {
    "product 4": (
        "2022 dosyası 5 Ekim 2022 kesimli çift yıl (2021+2022) toplamı ve "
        "6 Ekim–31 Aralık arası birebir 2021 kopyası içerdiği için veri bütünlüğü şüpheli."
    ),
    "product 6": (
        "2020 verisi product 7 ile %100 aynı, 2021 dosyası 2020+2021 çift sayımı ve "
        "geçersiz '29 February 2021' satırı içeriyor; 2022 ise 4 Aralık'a kadar product 7 ile %100 aynı."
    ),
}

UNIT_WEIGHT_KG: Dict[str, float] = {
    "product_1": 0.60,
    "product_2": 1.00,
    "product_3": 0.60,
    "product_5": 0.60,
    "product_7": 0.22,
}

YEARS: Tuple[int, ...] = (2020, 2021, 2022)

STANDARD_NAMED_COLUMNS: Tuple[str, ...] = (
    "Day",
    "Month",
    "Year",
    "daily_unit_sales",
    "previous_year_daily_unit_sales",
    "percentage_difference_daily_unit_sales",
    "daily_unit_sales_kg",
    "previous_year_daily_unit_sales_kg",
    "percentage_difference_daily_unit_sales_kg",
    "daily_unit_returns_kg",
    "previous_year_daily_unit_returns_kg",
    "points_of_distribution",
    "previous_year_points_of_distribution",
)

INFINITY_TOKENS = ("Infinity", "-Infinity", "∞", "-∞", "inf", "-inf")


@dataclass
class IngestionAudit:
    """Okuma ve şema düzeltme sırasında yapılan işlemlerin denetim kaydı."""

    raw_dir: str
    files_read: int = 0
    actions: List[str] = field(default_factory=list)
    excluded_products: Dict[str, str] = field(default_factory=lambda: dict(EXCLUDED_PRODUCTS))


def _coerce_numeric_series(series: pd.Series) -> Tuple[pd.Series, int]:
    """'Infinity'/'∞' metinlerini NaN'a çevirip sayısal seriye dönüştürür."""
    as_obj = series.astype(object)
    inf_mask = as_obj.isin(INFINITY_TOKENS)
    inf_count = int(inf_mask.sum())
    if inf_count > 0:
        as_obj = as_obj.mask(inf_mask, np.nan)
    numeric = pd.to_numeric(as_obj, errors="coerce")
    real_inf_mask = np.isinf(numeric.to_numpy(dtype=float, na_value=np.nan))
    if real_inf_mask.any():
        inf_count += int(real_inf_mask.sum())
        numeric = numeric.mask(real_inf_mask, np.nan)
    return numeric.astype(float), inf_count


def load_single_excel(
    filepath: Path,
    folder_name: str,
    product_id: str,
    year: int,
    audit: IngestionAudit,
) -> pd.DataFrame:
    """Tek bir ham .xlsx dosyasını salt-okunur okur ve dosya-özel şema kurallarını uygular."""
    df = pd.read_excel(filepath, sheet_name="Export")
    audit.files_read += 1

    # 1. Başlıksız (Unnamed) sütunları ve product 1 2021 S3 artakalan sütununu hariç tut
    unnamed_cols = [c for c in df.columns if str(c).startswith("Unnamed:")]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
        audit.actions.append(
            f"{filepath.name}: {len(unnamed_cols)} adet başlıksız (Unnamed) sütun çıkarıldı."
        )

    # 2. Tamamen boş satırları çıkar
    empty_rows = int(df.isna().all(axis=1).sum())
    if empty_rows > 0:
        df = df.dropna(how="all").copy()
        audit.actions.append(f"{filepath.name}: {empty_rows} adet tamamen boş satır çıkarıldı.")

    # 3. product 2 2022 sütun adı eşitlemesi
    if "previous_points_of_distribution" in df.columns:
        df = df.rename(
            columns={"previous_points_of_distribution": "previous_year_points_of_distribution"}
        )
        audit.actions.append(
            f"{filepath.name}: 'previous_points_of_distribution' -> 'previous_year_points_of_distribution' yeniden adlandırıldı."
        )

    # 4. product 1 2020 sütun kayması düzeltmesi
    if folder_name == "product 1" and year == 2020:
        df["daily_unit_returns_kg"] = df["percentage_difference_daily_unit_sales_kg"]
        df["percentage_difference_daily_unit_sales_kg"] = np.nan
        audit.actions.append(
            f"{filepath.name}: sütun kayması düzeltildi (percentage_difference_daily_unit_sales_kg -> daily_unit_returns_kg)."
        )

    # 5. product 2 2020 sütun kayması düzeltmesi
    if folder_name == "product 2" and year == 2020:
        df["daily_unit_returns_kg"] = df["percentage_difference_daily_unit_sales_kg"]
        df["points_of_distribution"] = df["previous_year_daily_unit_returns_kg"]
        df["percentage_difference_daily_unit_sales_kg"] = np.nan
        df["previous_year_daily_unit_returns_kg"] = np.nan
        df["previous_year_points_of_distribution"] = np.nan
        audit.actions.append(
            f"{filepath.name}: sütun kayması düzeltildi (daily_unit_returns_kg ve points_of_distribution doğru sütunlara taşındı)."
        )

    # 6. product 5 2022 özet satırını çıkar ve eksik Year hücrelerini 2022 ile doldur
    if folder_name == "product 5" and year == 2022:
        summary_mask = df["Day"].isna() & df["Month"].isna() & df["Year"].isna()
        summary_count = int(summary_mask.sum())
        if summary_count > 0:
            df = df.loc[~summary_mask].copy()
            audit.actions.append(
                f"{filepath.name}: {summary_count} adet toplam/özet satırı (Day/Month/Year boş, satır 367) çıkarıldı."
            )
        missing_year_count = int(df["Year"].isna().sum())
        if missing_year_count > 0:
            df["Year"] = df["Year"].fillna(2022)
            audit.actions.append(
                f"{filepath.name}: {missing_year_count} satırdaki eksik Year değeri 2022 olarak dolduruldu."
            )

    # 7. Sayısal sütunlarda 'Infinity' / '∞' metinlerini NaN'a dönüştür
    total_inf = 0
    for col in STANDARD_NAMED_COLUMNS:
        if col in ("Day", "Month", "Year"):
            continue
        if col in df.columns:
            df[col], inf_cnt = _coerce_numeric_series(df[col])
            total_inf += inf_cnt
    if total_inf > 0:
        audit.actions.append(
            f"{filepath.name}: {total_inf} adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü."
        )

    # Standart sütun sırası + ürün kimliği
    df = df.loc[:, list(STANDARD_NAMED_COLUMNS)].copy()
    df["product_id"] = product_id
    return df


def ingest_raw_dataset(raw_dir: Path = DEFAULT_RAW_DIR) -> Tuple[pd.DataFrame, IngestionAudit]:
    """Seçilen 5 temiz ürüne ait 15 ham Excel dosyasını salt-okunur okuyup birleştirir."""
    raw_dir = Path(raw_dir)
    audit = IngestionAudit(raw_dir=str(raw_dir))
    frames: List[pd.DataFrame] = []

    for folder_name, product_id in INCLUDED_PRODUCTS.items():
        for year in YEARS:
            filepath = raw_dir / folder_name / f"{folder_name} {year}.xlsx"
            if not filepath.exists():
                raise FileNotFoundError(f"Beklenen ham dosya bulunamadı: {filepath}")
            df_part = load_single_excel(filepath, folder_name, product_id, year, audit)
            frames.append(df_part)

    combined = pd.concat(frames, ignore_index=True)
    return combined, audit
