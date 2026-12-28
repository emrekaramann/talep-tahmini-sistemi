"""3. Bağımsız Mod (Kendi Verini Yükle - CSV) birim ve bütünlük testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.custom_csv_service import (
    forecast_custom_series,
    generate_sample_csv,
    get_available_models_for_length,
    guess_default_columns,
    prepare_daily_series,
    read_csv_safely,
)


def test_sample_csv_template_generation() -> None:
    raw = generate_sample_csv(n_days=180)
    df = read_csv_safely(raw)
    assert list(df.columns) == ["date", "demand"]
    assert len(df) == 180
    assert (df["demand"] >= 0).all()


def test_semicolon_and_latin1_csv_parsing() -> None:
    csv_text = "Tarih;Satış\n2024-01-01;100,5\n2024-01-02;200,25\n"
    df = read_csv_safely(csv_text.encode("latin-1", errors="ignore"))
    assert len(df.columns) == 2
    d_col, v_col = guess_default_columns(df)
    assert d_col == df.columns[0]
    assert v_col == df.columns[1]


def test_duplicate_dates_missing_days_and_negatives_cleaned() -> None:
    dates = pd.date_range("2024-01-01", periods=35, freq="D").tolist()
    # 2024-01-05 çıkar (eksik gün), 2024-01-03 tekrarla, 2024-01-10 negatif yap
    rows = []
    for d in dates:
        if d == pd.Timestamp("2024-01-05"):
            continue
        val = -25.0 if d == pd.Timestamp("2024-01-10") else 100.0
        rows.append({"date": d.strftime("%Y-%m-%d"), "demand": val})
    rows.append({"date": "2024-01-03", "demand": 50.0})

    df = pd.DataFrame(rows)
    prep = prepare_daily_series(df, date_col="date", value_col="demand")

    assert prep.n_days == 35
    assert prep.duplicate_rows_merged == 1
    assert prep.missing_days_filled == 1
    assert prep.negative_days_clipped == 1

    indexed = prep.daily_df.set_index("date")["demand"]
    assert indexed.loc[pd.Timestamp("2024-01-03")] == pytest.approx(150.0)
    assert indexed.loc[pd.Timestamp("2024-01-05")] == pytest.approx(0.0)
    assert indexed.loc[pd.Timestamp("2024-01-10")] == pytest.approx(0.0)
    assert (prep.daily_df["demand"] >= 0.0).all()


def test_less_than_28_days_raises_friendly_error() -> None:
    dates = pd.date_range("2024-01-01", periods=20, freq="D")
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "demand": [50.0] * 20})
    with pytest.raises(ValueError, match="en az 28 günlük veri"):
        prepare_daily_series(df, date_col="date", value_col="demand")


def test_sarima_guard_below_60_days() -> None:
    dates = pd.date_range("2024-01-01", periods=40, freq="D")
    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "demand": [100.0 + (i % 7) * 10 for i in range(40)]})
    prep = prepare_daily_series(df, date_col="date", value_col="demand")
    assert "SARIMA_Weekly" not in get_available_models_for_length(prep.n_days)
    with pytest.raises(ValueError, match="en az 60 günlük veri"):
        forecast_custom_series(prep, horizon=7, model_name="SARIMA_Weekly")


@pytest.mark.parametrize("horizon", [7, 14, 28])
@pytest.mark.parametrize("model_name", ["HoltWinters_Add7", "SeasonalNaive_7", "SARIMA_Weekly"])
def test_custom_forecasts_non_negative_and_scenario_ordered(horizon: int, model_name: str) -> None:
    raw = generate_sample_csv(n_days=180)
    df = read_csv_safely(raw)
    prep = prepare_daily_series(df, date_col="date", value_col="demand")
    res = forecast_custom_series(prep, horizon=horizon, model_name=model_name)

    fdf = res.forecast_df
    assert len(fdf) == horizon
    assert fdf["date"].iloc[0] == prep.date_max + pd.Timedelta(days=1)
    assert fdf[["conservative", "expected", "high"]].isna().sum().sum() == 0
    assert (fdf["conservative"] >= 0.0).all()
    assert (fdf["conservative"] <= fdf["expected"]).all()
    assert (fdf["expected"] <= fdf["high"]).all()
