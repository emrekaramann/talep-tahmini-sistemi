"""Aşama 3 veri boru hattı birim ve bütünlük testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import OUTPUT_COLUMNS, build_clean_dataset
from src.data.ingestion import DEFAULT_RAW_DIR, ingest_raw_dataset
from src.data.validation import EXPECTED_TOTAL_ROWS, validate_clean_dataset


@pytest.fixture(scope="module")
def clean_df() -> pd.DataFrame:
    ingested, _ = ingest_raw_dataset(raw_dir=DEFAULT_RAW_DIR)
    df, _ = build_clean_dataset(ingested)
    return df


def test_total_row_count_is_5480(clean_df: pd.DataFrame) -> None:
    assert len(clean_df) == EXPECTED_TOTAL_ROWS == 5480


def test_standard_schema_columns(clean_df: pd.DataFrame) -> None:
    assert tuple(clean_df.columns) == OUTPUT_COLUMNS


def test_no_missing_dates_or_duplicates(clean_df: pd.DataFrame) -> None:
    assert clean_df.duplicated(subset=["product_id", "date"]).sum() == 0
    expected_dates = pd.Series(pd.date_range("2020-01-01", "2022-12-31", freq="D"))
    for pid, grp in clean_df.groupby("product_id"):
        actual_dates = grp["date"].sort_values().reset_index(drop=True)
        assert len(actual_dates) == 1096, f"{pid} için 1096 gün bekleniyordu"
        assert actual_dates.equals(expected_dates), f"{pid} takvim ızgarası eksik/hatalı"


def test_demand_kg_has_no_nan_or_negative(clean_df: pd.DataFrame) -> None:
    assert clean_df["demand_kg"].isna().sum() == 0
    assert (clean_df["demand_kg"] < 0).sum() == 0


def test_product5_2022_summary_row_removed(clean_df: pd.DataFrame) -> None:
    p5 = clean_df.loc[clean_df["product_id"] == "product_5"]
    assert p5["demand_kg"].max() < 5000.0
    assert p5["raw_demand_kg"].max() < 5000.0
    # 6 Ekim - 31 Aralık 2022 eksik Year satırları 2022 olarak doldurulmuş olmalı
    p5_q4_2022 = p5.loc[(p5["date"] >= "2022-10-06") & (p5["date"] <= "2022-12-31")]
    assert len(p5_q4_2022) == 87
    assert (p5_q4_2022["is_holiday_closed"] == 0).sum() == 87


def test_product1_and_product2_2020_column_shift_fixed(clean_df: pd.DataFrame) -> None:
    p1_2020 = clean_df.loc[(clean_df["product_id"] == "product_1") & (clean_df["date"].dt.year == 2020)]
    p2_2020 = clean_df.loc[(clean_df["product_id"] == "product_2") & (clean_df["date"].dt.year == 2020)]
    # product_1 2020: 363 gözlenen günden 1'i ('Infinity' -> NaN), 362 geçerli returns_ratio
    assert p1_2020["returns_ratio"].notna().sum() == 362
    assert p2_2020["returns_ratio"].notna().sum() == 362
    assert (p2_2020["points_of_distribution"] > 0).sum() == 362


def test_product4_and_product6_excluded(clean_df: pd.DataFrame) -> None:
    pids = set(clean_df["product_id"].unique())
    assert "product_4" not in pids
    assert "product_6" not in pids
    assert pids == {"product_1", "product_2", "product_3", "product_5", "product_7"}


def test_float_epsilon_not_flagged_as_negative(clean_df: pd.DataFrame) -> None:
    # product_5 2021-01-02: raw_demand_kg = -8.88e-16 -> demand_kg=0.0, was_negative_net_sales=0
    row = clean_df.loc[
        (clean_df["product_id"] == "product_5") & (clean_df["date"] == pd.Timestamp("2021-01-02"))
    ].iloc[0]
    assert row["demand_kg"] == 0.0
    assert row["was_negative_net_sales"] == 0


def test_validation_module_passes_all(clean_df: pd.DataFrame) -> None:
    report = validate_clean_dataset(clean_df)
    assert report.all_passed, [c for c in report.checks if not c.passed]


def test_saved_parquet_and_csv_outputs_exist_and_match(clean_df: pd.DataFrame) -> None:
    parquet_path = PROJECT_ROOT / "data" / "processed" / "clean_daily_demand.parquet"
    csv_path = PROJECT_ROOT / "data" / "processed" / "clean_daily_demand.csv"
    report_path = PROJECT_ROOT / "reports" / "asama3_veri_kalitesi_raporu.md"

    assert parquet_path.exists(), f"Parquet dosyası bulunamadı: {parquet_path}"
    assert csv_path.exists(), f"CSV dosyası bulunamadı: {csv_path}"
    assert report_path.exists(), f"Kalite raporu bulunamadı: {report_path}"

    df_pq = pd.read_parquet(parquet_path)
    df_csv = pd.read_csv(csv_path, parse_dates=["date"])
    assert len(df_pq) == len(clean_df) == 5480
    assert len(df_csv) == len(clean_df) == 5480
    assert tuple(df_pq.columns) == OUTPUT_COLUMNS
