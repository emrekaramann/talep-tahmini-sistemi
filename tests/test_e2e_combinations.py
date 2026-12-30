"""
Tam Kombinasyon (E2E) ve Streamlit AppTest Doğrulama Paketi:
  A) Son Kullanıcı Modu: 5 ürün x 3 ufuk x 2 birim = 30 kombinasyon + PicklingError koruması
  B) Uzman Analitik Modu: 5 sekme veri/model/backtest/tahmin akışları + geçersiz giriş korumaları
  C) Kendi Verini Yükle (CSV): Virgül & noktalı virgül pozitif senaryolar + 9 negatif hata senaryosu
  D) Streamlit AppTest: streamlit_app.py 3 modda exception olmadan render doğrulaması
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.custom_csv_service import (
    forecast_custom_series,
    generate_sample_csv,
    prepare_daily_series,
    read_csv_safely,
)
from src.services.forecast_service import AVAILABLE_MODELS, ForecastService

PRODUCTS = ("product_1", "product_2", "product_3", "product_5", "product_7")
HORIZONS = (7, 14, 28)
UNIT_MODES = ("kg", "unit")


@pytest.fixture(scope="module")
def service() -> ForecastService:
    return ForecastService(project_root=PROJECT_ROOT)


# -----------------------------------------------------------------------------
# A) Son Kullanıcı Modu: 5 x 3 x 2 = 30 Kombinasyon + Cache Güvenliği
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("product_id", PRODUCTS)
@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("unit_mode", UNIT_MODES)
def test_e2e_end_user_all_30_combinations(
    service: ForecastService, product_id: str, horizon: int, unit_mode: str
) -> None:
    res = service.forecast(
        product_id=product_id,
        horizon=horizon,
        model_name=None,
        unit_mode=unit_mode,
        history_days=60,
    )
    fdf = res.forecast_df
    assert len(fdf) == horizon
    assert fdf["date"].iloc[0] == pd.Timestamp("2023-01-01")
    assert fdf[["conservative", "expected", "high"]].isna().sum().sum() == 0
    assert (fdf["conservative"] >= 0.0).all()
    assert (fdf["conservative"] <= fdf["expected"]).all()
    assert (fdf["expected"] <= fdf["high"]).all()
    assert res.total_expected >= 0.0
    assert len(res.history_df) == 60


def test_e2e_no_cache_data_on_forecast_result_apps() -> None:
    """Özel dataclass (ForecastResult) döndüren get_cached_forecast @st.cache_resource kullanmalıdır."""
    for fname in ("streamlit_app.py", "app.py", "user_app.py"):
        src = (PROJECT_ROOT / fname).read_text(encoding="utf-8")
        assert "@st.cache_resource(show_spinner=False)\ndef get_cached_forecast" in src, (
            f"{fname} içinde get_cached_forecast @st.cache_resource ile tanımlanmalıdır!"
        )
        assert "@st.cache_data(show_spinner=False)\ndef get_cached_forecast" not in src


# -----------------------------------------------------------------------------
# B) Uzman Analitik Modu: 5 Sekme ve Geçersiz Giriş Korumaları
# -----------------------------------------------------------------------------
def test_e2e_expert_mode_tabs_data_and_backtest_coverage(service: ForecastService) -> None:
    # Sekme 1 & 2: 5 temiz ürün x 1096 gün
    assert len(service.clean_df) == 5480
    assert set(service.products) == set(PRODUCTS)

    # Sekme 3: 5 ürün x 3 ufuk x 7 model = 105 benchmark satırı
    assert len(service.results_df) == 105
    assert service.results_df[["wape_pooled", "mase_fold_mean", "mae_pooled", "rmse_pooled"]].isna().sum().sum() == 0

    # Sekme 4: Backtest tüm ürün x ufuk x model x 12 fold kapsıyor
    preds = service.preds_df
    assert set(preds["product_id"].unique()) == set(PRODUCTS)
    assert set(preds["horizon"].unique()) == set(HORIZONS)
    assert set(preds["model"].unique()) == set(AVAILABLE_MODELS)
    assert len(preds["fold_id"].unique()) == 12


@pytest.mark.parametrize("model_name", ["HoltWinters_Add7", "SARIMA_Weekly", "RandomForest_Direct", "XGBoost_Direct"])
def test_e2e_expert_manual_model_selection(service: ForecastService, model_name: str) -> None:
    res = service.forecast(product_id="product_3", horizon=14, model_name=model_name, unit_mode="kg")
    assert res.selection_mode == "manual"
    assert res.model_name == model_name
    assert len(res.forecast_df) == 14
    assert (res.forecast_df["expected"] >= 0.0).all()


def test_e2e_invalid_service_inputs_raise_value_error(service: ForecastService) -> None:
    with pytest.raises(ValueError):
        service.forecast(product_id="product_999", horizon=7)
    with pytest.raises(ValueError):
        service.forecast(product_id="product_1", horizon=99)
    with pytest.raises(ValueError):
        service.forecast(product_id="product_1", horizon=7, model_name="UnknownModel")
    with pytest.raises(ValueError):
        service.forecast(product_id="product_1", horizon=7, unit_mode="ton")


# -----------------------------------------------------------------------------
# C) Kendi Verini Yükle (CSV): Pozitif (Virgül & Noktalı Virgül) + Negatif Senaryolar
# -----------------------------------------------------------------------------
@pytest.mark.parametrize("sep", [",", ";"])
@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("model_name", ["HoltWinters_Add7", "SeasonalNaive_7", "SARIMA_Weekly"])
def test_e2e_custom_csv_positive_matrix(sep: str, horizon: int, model_name: str) -> None:
    raw = generate_sample_csv(n_days=180)
    if sep == ";":
        text = raw.decode("utf-8").replace(",", ";")
        raw = text.encode("utf-8")

    df = read_csv_safely(raw)
    prep = prepare_daily_series(df, date_col="date", value_col="demand")
    res = forecast_custom_series(prep, horizon=horizon, model_name=model_name)

    assert len(res.forecast_df) == horizon
    assert (res.forecast_df["conservative"] >= 0.0).all()
    assert (res.forecast_df["conservative"] <= res.forecast_df["expected"]).all()
    assert (res.forecast_df["expected"] <= res.forecast_df["high"]).all()


def test_e2e_custom_csv_negative_scenarios_return_turkish_guidance() -> None:
    # 1. Boş CSV
    with pytest.raises(ValueError, match="boş"):
        read_csv_safely(b"")

    # 2. CSV dışı / ikili (Excel PK) dosya
    with pytest.raises(ValueError, match="CSV"):
        read_csv_safely(b"PK\x03\x04\x14\x00\x00\x00dummy_xlsx_bytes")

    # 3. Tek sütunlu bozuk CSV
    with pytest.raises(ValueError, match="2 sütun"):
        read_csv_safely(b"only_col\n1\n2\n3\n")

    # 4. Bozuk tarih sütunu
    bad_dates = pd.DataFrame({"date": ["abc", "def", "xyz"] * 12, "demand": [100.0] * 36})
    with pytest.raises(ValueError, match="geçerli satır"):
        prepare_daily_series(bad_dates, date_col="date", value_col="demand")

    # 5. Metin içeren sayısal olmayan talep sütunu
    dates = pd.date_range("2024-01-01", periods=35, freq="D").strftime("%Y-%m-%d")
    bad_vals = pd.DataFrame({"date": dates, "demand": ["yok"] * 35})
    with pytest.raises(ValueError, match="geçerli satır"):
        prepare_daily_series(bad_vals, date_col="date", value_col="demand")

    # 6. Aynı sütunu hem tarih hem talep seçme
    valid_df = pd.DataFrame({"date": dates, "demand": [50.0] * 35})
    with pytest.raises(ValueError, match="farklı olmalıdır"):
        prepare_daily_series(valid_df, date_col="date", value_col="date")

    # 7. 28 günden az veri
    short_df = pd.DataFrame({"date": dates[:15], "demand": [50.0] * 15})
    with pytest.raises(ValueError, match="en az 28 günlük"):
        prepare_daily_series(short_df, date_col="date", value_col="demand")

    # 8. 60 günden az veride SARIMA_Weekly seçimi
    prep_35 = prepare_daily_series(valid_df, date_col="date", value_col="demand")
    with pytest.raises(ValueError, match="en az 60 günlük"):
        forecast_custom_series(prep_35, horizon=7, model_name="SARIMA_Weekly")

    # 9. Tüm talep değerleri sıfır
    zero_df = pd.DataFrame({"date": dates, "demand": [0.0] * 35})
    with pytest.raises(ValueError, match="sıfır"):
        prepare_daily_series(zero_df, date_col="date", value_col="demand")


# -----------------------------------------------------------------------------
# D) Streamlit AppTest: 3 Modda Exception Olmadan Render Doğrulaması
# -----------------------------------------------------------------------------
def test_e2e_streamlit_apptest_all_three_modes() -> None:
    app_path = str(PROJECT_ROOT / "streamlit_app.py")
    at = AppTest.from_file(app_path, default_timeout=45)

    # 1. Varsayılan: Son Kullanıcı Modu
    at.run()
    assert not at.exception, f"Son Kullanıcı Modu hata verdi: {at.exception}"

    # 2. Uzman Analitik Modu
    at.sidebar.radio[0].set_value("Uzman Analitik Modu").run()
    assert not at.exception, f"Uzman Analitik Modu hata verdi: {at.exception}"

    # 3. Kendi Verini Yükle (CSV) Modu
    at.sidebar.radio[0].set_value("Kendi Verini Yükle (CSV)").run()
    assert not at.exception, f"Kendi Verini Yükle (CSV) Modu hata verdi: {at.exception}"
