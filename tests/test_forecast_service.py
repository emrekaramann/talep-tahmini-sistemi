"""Aşama 5: ForecastService ve Streamlit arayüzleri (app.py, user_app.py) birim testleri."""

from __future__ import annotations

import ast
import py_compile
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.forecast_service import ForecastService, classify_reliability


@pytest.fixture(scope="module")
def service() -> ForecastService:
    return ForecastService(project_root=PROJECT_ROOT)


def test_auto_best_model_matches_benchmark_csv(service: ForecastService) -> None:
    bench = pd.read_csv(PROJECT_ROOT / "data" / "processed" / "benchmark_results.csv")
    for pid in service.products:
        for h in (7, 14, 28):
            expected_best = (
                bench.loc[(bench["product_id"] == pid) & (bench["horizon"] == h)]
                .sort_values(["wape_pooled", "mase_fold_mean"], ascending=True)
                .iloc[0]["model"]
            )
            chosen = service.get_best_model_row(pid, h)["model"]
            assert chosen == expected_best, f"{pid} h={h}: beklenen {expected_best}, seçilen {chosen}"


@pytest.mark.parametrize("horizon", [7, 14, 28])
def test_future_forecasts_valid_dates_and_non_negative(service: ForecastService, horizon: int) -> None:
    res = service.forecast(product_id="product_1", horizon=horizon, model_name=None, unit_mode="kg")
    fdf = res.forecast_df
    assert len(fdf) == horizon
    assert fdf["date"].iloc[0] == pd.Timestamp("2023-01-01")
    assert fdf["date"].iloc[-1] == pd.Timestamp("2023-01-01") + pd.Timedelta(days=horizon - 1)
    assert fdf[["conservative", "expected", "high"]].isna().sum().sum() == 0
    assert (fdf["expected"] >= 0.0).all()
    assert (fdf["conservative"] >= 0.0).all()
    assert (fdf["high"] >= 0.0).all()


@pytest.mark.parametrize("pid", ["product_1", "product_2", "product_3", "product_5", "product_7"])
def test_scenario_ordering_guaranteed(service: ForecastService, pid: str) -> None:
    res = service.forecast(product_id=pid, horizon=14, model_name="HoltWinters_Add7", unit_mode="kg")
    fdf = res.forecast_df
    assert (fdf["conservative"] >= 0.0).all()
    assert (fdf["conservative"] <= fdf["expected"]).all()
    assert (fdf["expected"] <= fdf["high"]).all()


def test_reliability_classification_rules() -> None:
    # Yüksek: WAPE < 0.22 ve Fold Ort. MASE < 0.90 (ör. product_7 7g)
    r_high = classify_reliability(wape_pooled=0.1887, mase_fold_mean=0.873)
    assert r_high.label == "Yüksek Güvenilirlik"
    assert r_high.level == "high"

    # Orta: product_7 28g senaryosu (WAPE=0.2033 <= 0.25, Fold Ort. MASE=0.975 <= 1.00, ama >= 0.90)
    r_p7_28 = classify_reliability(wape_pooled=0.2033, mase_fold_mean=0.975)
    assert r_p7_28.label == "Orta Güvenilirlik"
    assert r_p7_28.level == "medium"

    # Orta: WAPE <= 0.30 ve Fold Ort. MASE <= 1.00
    r_med = classify_reliability(wape_pooled=0.2867, mase_fold_mean=0.881)
    assert r_med.label == "Orta Güvenilirlik"

    # Düşük: WAPE > 0.30
    r_low1 = classify_reliability(wape_pooled=0.33, mase_fold_mean=0.95)
    assert r_low1.label == "Düşük Güvenilirlik"
    assert r_low1.level == "low"

    # Düşük: WAPE > 0.25 ve Fold Ort. MASE > 1.00
    r_low2 = classify_reliability(wape_pooled=0.27, mase_fold_mean=1.05)
    assert r_low2.label == "Düşük Güvenilirlik"


def test_unit_conversion_consistent_with_unit_weight(service: ForecastService) -> None:
    res_kg = service.forecast(product_id="product_7", horizon=7, model_name="HoltWinters_Add7", unit_mode="kg")
    res_unit = service.forecast(product_id="product_7", horizon=7, model_name="HoltWinters_Add7", unit_mode="unit")

    assert res_unit.unit_weight_kg == pytest.approx(0.22)
    assert res_unit.unit_note is not None and "0,22" in res_unit.unit_note
    assert res_unit.total_expected == pytest.approx(res_kg.total_expected / 0.22, rel=1e-2)
    assert np.allclose(
        res_unit.forecast_df["expected"].to_numpy(),
        res_kg.forecast_df["expected"].to_numpy() / 0.22,
        rtol=1e-2,
        atol=0.1,
    )


def test_streamlit_apps_compile_cleanly() -> None:
    for fname in ("app.py", "user_app.py", "streamlit_app.py"):
        fpath = PROJECT_ROOT / fname
        assert fpath.exists(), f"{fname} bulunamadı"
        py_compile.compile(str(fpath), doraise=True)
        src_text = fpath.read_text(encoding="utf-8")
        ast.parse(src_text)
        assert "/home/emre/Desktop" not in src_text, f"{fname} içinde sabit yerel yol bulundu!"

    # Son kullanıcı arayüzünde teknik jargon olmamalı
    user_src = (PROJECT_ROOT / "user_app.py").read_text(encoding="utf-8")
    for forbidden in ("SARIMA", "RMSE", "MASE", "hiperparametre"):
        assert forbidden not in user_src, f"user_app.py içinde teknik terim bulundu: {forbidden}"


def test_manual_ml_model_and_markdown_export(service: ForecastService) -> None:
    res = service.forecast(product_id="product_2", horizon=28, model_name="XGBoost_Direct", unit_mode="kg")
    assert res.selection_mode == "manual"
    assert res.model_name == "XGBoost_Direct"
    assert len(res.forecast_df) == 28
    md_plain = service.render_markdown_summary(res, include_technical=False)
    md_tech = service.render_markdown_summary(res, include_technical=True)
    assert "Talep Tahmini ve Analitik Arayüz Sistemi" in md_plain
    assert "MASE" not in md_plain
    assert "Fold Ort. MASE" in md_tech
