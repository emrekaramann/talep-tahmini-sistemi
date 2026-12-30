"""
Kendi Verini Yükle (CSV) — Bağımsız Tek-Değişkenli Hızlı Talep Tahmini Servisi.

Özellikler:
  - Tek tıkla indirilebilir 180 günlük örnek CSV şablonu (date, demand)
  - Virgül (,) veya noktalı virgül (;) ve UTF-8 / Latin-1 uyumlu güvenli CSV okuyucu
  - Otomatik tarih & talep sütunu ön-seçimi
  - Tekrarlı tarihleri toplama (sum), eksik takvim günlerini 0 ile doldurma, negatifleri 0'a kırpma
  - En az 28 günlük veri kontrolü (SARIMA_Weekly için >= 60 gün)
  - HoltWinters_Add7 (varsayılan), SeasonalNaive_7 ve SARIMA_Weekly tahmin motoru + senaryo bandı
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd

from src.models.baselines import SeasonalNaiveModel, _clip_non_negative
from src.models.statistical import HoltWintersAdditiveModel, SarimaWeeklyModel

DOW_TR_FULL = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
MIN_REQUIRED_DAYS = 28
MIN_SARIMA_DAYS = 60


@dataclass
class PreparedSeries:
    daily_df: pd.DataFrame  # sütunlar: date (datetime64), demand (float >= 0)
    n_days: int
    date_min: pd.Timestamp
    date_max: pd.Timestamp
    duplicate_rows_merged: int
    missing_days_filled: int
    negative_days_clipped: int


@dataclass
class CustomForecastResult:
    model_name: str
    horizon: int
    prepared: PreparedSeries
    forecast_df: pd.DataFrame  # date, day_name, conservative, expected, high
    history_df: pd.DataFrame  # son 60 gün: date, demand
    total_expected: float
    total_conservative: float
    total_high: float
    peak_date: pd.Timestamp
    peak_day_name: str
    peak_value: float
    prev_period_total: float
    pct_change_vs_prev: float
    residual_std: float


def generate_sample_csv(n_days: int = 180, start_date: str = "2024-01-01") -> bytes:
    """Test ve demo amaçlı 180 günlük temiz, mevsimsel örnek CSV (date,demand) üretir."""
    n_days = max(180, int(n_days))
    rng = np.random.default_rng(42)
    dates = pd.date_range(start_date, periods=n_days, freq="D")

    dow_effect = np.array([1.15, 1.05, 1.12, 1.18, 1.02, 0.72, 0.76])
    trend = np.linspace(480.0, 560.0, n_days)
    annual = 45.0 * np.sin(2.0 * np.pi * np.arange(n_days) / 180.0)
    noise = rng.normal(0.0, 32.0, size=n_days)

    demand = (trend + annual) * dow_effect[dates.dayofweek] + noise
    demand = np.round(np.clip(demand, 20.0, None), 2)

    df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "demand": demand})
    return df.to_csv(index=False).encode("utf-8")


def read_csv_safely(raw_bytes: bytes) -> pd.DataFrame:
    """Virgül/noktalı virgül ayırıcısını ve UTF-8/Latin-1 kodlamasını otomatik algılayarak CSV okur."""
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        raise ValueError("Yüklenen CSV dosyası boş görünüyor. Lütfen tarih ve satış verisi içeren bir dosya seçin.")

    if raw_bytes[:2] == b"PK" or b"\x00" in raw_bytes[:1024]:
        raise ValueError(
            "Yüklenen dosya geçerli bir CSV metin dosyası değil (Excel veya ikili dosya olabilir). "
            "Lütfen dosyanızı .csv formatında kaydedip tekrar yükleyin."
        )

    text = None
    for enc in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("CSV dosya kodlaması okunamadı. Lütfen UTF-8 veya Latin-1 formatında yükleyin.")

    first_lines = [ln for ln in text.splitlines()[:5] if ln.strip()]
    if not first_lines:
        raise ValueError("CSV dosyasında okunabilir satır bulunamadı.")

    header = first_lines[0]
    sep = ";" if header.count(";") > header.count(",") else ","

    try:
        df = pd.read_csv(io.StringIO(text), sep=sep)
    except Exception as exc:
        raise ValueError(
            "CSV dosyası ayrıştırılamadı. Sütun ayırıcılarının (virgül veya noktalı virgül) tutarlı olduğundan emin olun."
        ) from exc

    if df.empty or len(df.columns) < 2:
        raise ValueError("CSV dosyası en az bir tarih ve bir talep sütunu (2 sütun) içermelidir.")
    return df


def guess_default_columns(df: pd.DataFrame) -> Tuple[str, str]:
    """Tarih ve sayısal talep sütunlarını otomatik ön-seçer."""
    cols = list(df.columns)
    date_col = cols[0]
    for c in cols:
        low = str(c).strip().lower()
        if any(tok in low for tok in ("date", "tarih", "day", "gun", "gün", "time")):
            date_col = c
            break
    else:
        for c in cols:
            parsed = pd.to_datetime(df[c].head(30), errors="coerce")
            if parsed.notna().mean() >= 0.8:
                date_col = c
                break

    other_cols = [c for c in cols if c != date_col]
    val_col = other_cols[0]
    for c in other_cols:
        low = str(c).strip().lower()
        if any(tok in low for tok in ("demand", "sales", "satis", "satış", "talep", "qty", "miktar", "kg", "unit")):
            val_col = c
            break
    else:
        for c in other_cols:
            if pd.api.types.is_numeric_dtype(df[c]):
                val_col = c
                break

    return date_col, val_col


def _coerce_numeric_column(series: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce").astype(float)
    cleaned = series.astype(str).str.strip().str.replace(" ", "", regex=False)
    # Ondalık virgül desteği (örn. "123,45")
    comma_decimal = cleaned.str.contains(",", regex=False) & (~cleaned.str.contains(r"\.", regex=True))
    cleaned = cleaned.where(~comma_decimal, cleaned.str.replace(",", ".", regex=False))
    return pd.to_numeric(cleaned, errors="coerce").astype(float)


def prepare_daily_series(
    df: pd.DataFrame,
    date_col: str,
    value_col: str,
    min_days: int = MIN_REQUIRED_DAYS,
) -> PreparedSeries:
    """
    Seçilen tarih ve talep sütunlarını temiz günlük seriye dönüştürür:
      - Tekrarlı tarihleri toplar (sum)
      - Eksik takvim günlerini 0.0 ile doldurur
      - Negatif değerleri 0.0'a kırpar
      - En az `min_days` (28) günlük veri doğrular
    """
    if date_col not in df.columns or value_col not in df.columns:
        raise ValueError("Seçilen tarih veya talep sütunu tabloda bulunamadı.")
    if date_col == value_col:
        raise ValueError("Tarih sütunu ile talep sütunu farklı olmalıdır.")

    work = pd.DataFrame(
        {
            "date": pd.to_datetime(df[date_col], errors="coerce"),
            "demand": _coerce_numeric_column(df[value_col]),
        }
    ).dropna(subset=["date", "demand"])

    if work.empty:
        raise ValueError(
            f"'{date_col}' tarih ve '{value_col}' sayısal talep sütunlarından geçerli satır ayrıştırılamadı."
        )

    work["date"] = work["date"].dt.normalize()
    raw_valid_rows = len(work)

    daily = work.groupby("date", as_index=False)["demand"].sum().sort_values("date")
    duplicate_rows_merged = raw_valid_rows - len(daily)

    date_min = pd.Timestamp(daily["date"].min())
    date_max = pd.Timestamp(daily["date"].max())
    full_range = pd.date_range(date_min, date_max, freq="D")

    if len(full_range) < min_days:
        raise ValueError(
            f"Güvenilir haftalık tahmin için en az {min_days} günlük veri gereklidir "
            f"(yüklenen tarih aralığı: {len(full_range)} gün: {date_min.strftime('%Y-%m-%d')} – {date_max.strftime('%Y-%m-%d')})."
        )

    grid = daily.set_index("date").reindex(full_range)
    grid.index.name = "date"
    missing_days_filled = int(grid["demand"].isna().sum())
    grid["demand"] = grid["demand"].fillna(0.0)

    neg_mask = grid["demand"] < 0.0
    negative_days_clipped = int(neg_mask.sum())
    grid["demand"] = np.clip(grid["demand"].to_numpy(dtype=float), 0.0, None)
    grid = grid.reset_index()

    if float(grid["demand"].sum()) <= 0.0:
        raise ValueError(
            "Seçilen talep sütunundaki tüm değerler sıfır veya geçersiz. "
            "Tahmin üretebilmek için pozitif satış/talep değerleri içeren bir sütun seçin."
        )

    return PreparedSeries(
        daily_df=grid,
        n_days=int(len(grid)),
        date_min=date_min,
        date_max=date_max,
        duplicate_rows_merged=int(duplicate_rows_merged),
        missing_days_filled=missing_days_filled,
        negative_days_clipped=negative_days_clipped,
    )


def get_available_models_for_length(n_days: int) -> List[str]:
    models = ["HoltWinters_Add7", "SeasonalNaive_7"]
    if n_days >= MIN_SARIMA_DAYS:
        models.append("SARIMA_Weekly")
    return models


def _estimate_residual_std(y: np.ndarray) -> float:
    """Son dönem haftalık fark artıklarından (max 90 gün) dayanıklı standart sapma kestirir."""
    tail = y[-min(len(y), 90) :]
    if len(tail) > 7:
        resid = tail[7:] - tail[:-7]
        # Ölçekleme: diff(7) varyansı ~ 2 * sigma_e^2 olduğundan sqrt(2)'ye bölünür
        std = float(np.std(resid, ddof=1) / np.sqrt(2.0))
    else:
        std = float(np.std(tail, ddof=1)) if len(tail) > 1 else 0.0
    return max(0.0, std)


def forecast_custom_series(
    prepared: PreparedSeries,
    horizon: int = 14,
    model_name: str = "HoltWinters_Add7",
    history_days: int = 60,
) -> CustomForecastResult:
    """Temizlenmiş tek-değişkenli seri üzerinde seçilen modelle ileriye dönük tahmin ve senaryo bandı üretir."""
    horizon = int(horizon)
    if horizon not in (7, 14, 28):
        raise ValueError(f"Tahmin ufku 7, 14 veya 28 olmalıdır, verilen: {horizon}")

    y = prepared.daily_df["demand"].to_numpy(dtype=float)

    if model_name == "HoltWinters_Add7":
        preds = HoltWintersAdditiveModel(seasonal_periods=7).fit_predict(y, horizon=horizon)
    elif model_name == "SeasonalNaive_7":
        preds = SeasonalNaiveModel(season_length=7).fit_predict(y, horizon=horizon)
    elif model_name == "SARIMA_Weekly":
        if prepared.n_days < MIN_SARIMA_DAYS:
            raise ValueError(
                f"SARIMA_Weekly modeli için en az {MIN_SARIMA_DAYS} günlük veri gereklidir (mevcut: {prepared.n_days} gün)."
            )
        preds = SarimaWeeklyModel().fit_predict(y, horizon=horizon)
    else:
        raise ValueError(f"Desteklenmeyen model: {model_name}")

    expected = _clip_non_negative(preds)
    sigma = _estimate_residual_std(y)
    # %10 – %90 yaklaşık simetrik senaryo bandı (z ≈ 1.2816), 0 <= Temkinli <= Beklenen <= Yüksek
    band = 1.2816 * sigma
    conservative = np.maximum(0.0, expected - band)
    high = np.maximum(expected, expected + band)

    future_dates = pd.date_range(prepared.date_max + pd.Timedelta(days=1), periods=horizon, freq="D")
    forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "day_name": [DOW_TR_FULL[d.dayofweek] for d in future_dates],
            "conservative": np.round(conservative, 2),
            "expected": np.round(expected, 2),
            "high": np.round(high, 2),
        }
    )

    history_df = prepared.daily_df.tail(history_days).copy()
    prev_period_total = float(prepared.daily_df.tail(horizon)["demand"].sum())
    total_expected = float(np.sum(expected))
    total_conservative = float(np.sum(conservative))
    total_high = float(np.sum(high))
    pct_change = (
        ((total_expected - prev_period_total) / prev_period_total * 100.0)
        if prev_period_total > 0
        else 0.0
    )

    peak_idx = int(np.argmax(expected))
    peak_date = pd.Timestamp(future_dates[peak_idx])
    peak_day_name = DOW_TR_FULL[peak_date.dayofweek]
    peak_value = float(expected[peak_idx])

    return CustomForecastResult(
        model_name=model_name,
        horizon=horizon,
        prepared=prepared,
        forecast_df=forecast_df,
        history_df=history_df,
        total_expected=round(total_expected, 2),
        total_conservative=round(total_conservative, 2),
        total_high=round(total_high, 2),
        peak_date=peak_date,
        peak_day_name=peak_day_name,
        peak_value=round(peak_value, 2),
        prev_period_total=round(prev_period_total, 2),
        pct_change_vs_prev=round(pct_change, 2),
        residual_std=round(sigma, 2),
    )
