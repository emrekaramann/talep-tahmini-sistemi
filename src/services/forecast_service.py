"""
Tahmin Servisi (Forecast Service):
- Otomatik en iyi model seçimi (Pooled WAPE tabanlı) veya manuel model seçimi
- Tüm temiz veri (2020-2022) üzerinde eğitim ve ileriye dönük 7/14/28 günlük tahmin (2023-01-01+)
- Ampirik 12-fold artık (residual) dağılımına dayalı Temkinli / Beklenen / Yüksek Talep senaryoları
- Ölçülebilir güvenilirlik etiketi (Pooled WAPE ve Fold Ort. MASE kuralları)
- Kilogram (kg) / Tahmini Adet birim dönüşümü ve özet rapor üretimi
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.features.engineering import build_features_for_product
from src.models.baselines import MovingAverageModel, NaiveModel, SeasonalNaiveModel
from src.models.ml_models import RandomForestDirectModel, XGBoostDirectModel
from src.models.statistical import HoltWintersAdditiveModel, SarimaWeeklyModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOW_TR_FULL = ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]

AVAILABLE_MODELS: Tuple[str, ...] = (
    "Naive",
    "SeasonalNaive_7",
    "MovingAverage_7",
    "HoltWinters_Add7",
    "SARIMA_Weekly",
    "RandomForest_Direct",
    "XGBoost_Direct",
)


@dataclass(frozen=True)
class ReliabilityAssessment:
    label: str
    level: str  # "high" | "medium" | "low"
    wape_pooled: float
    mase_fold_mean: float
    plain_explanation: str


@dataclass
class ForecastResult:
    product_id: str
    horizon: int
    model_name: str
    selection_mode: str  # "auto" | "manual"
    unit_mode: str  # "kg" | "unit"
    unit_label: str
    unit_weight_kg: float
    unit_note: Optional[str]
    forecast_df: pd.DataFrame
    history_df: pd.DataFrame
    total_expected: float
    total_conservative: float
    total_high: float
    peak_date: pd.Timestamp
    peak_day_name: str
    peak_value: float
    prev_period_total: float
    pct_change_vs_prev: float
    q10_residual_kg: float
    q90_residual_kg: float
    reliability: ReliabilityAssessment


def classify_reliability(wape_pooled: float, mase_fold_mean: float) -> ReliabilityAssessment:
    """
    Ölçülebilir güvenilirlik etiketi (Fold Ort. MASE tabanlı kural):
      - Yüksek: Pooled WAPE < 0.22 ve Fold Ort. MASE < 0.90
      - Orta  : Yüksek değilse; (Pooled WAPE <= 0.30 ve Fold Ort. MASE <= 1.00) veya (Pooled WAPE <= 0.25)
      - Düşük : Diğer durumlar
    """
    w = float(wape_pooled)
    m = float(mase_fold_mean)

    if w < 0.22 and m < 0.90:
        return ReliabilityAssessment(
            label="Yüksek Güvenilirlik",
            level="high",
            wape_pooled=w,
            mase_fold_mean=m,
            plain_explanation=(
                "Geçmiş 12 test döneminde tahmin sapması düşük ve istikrarlıdır. "
                "Sipariş ve stok planlamasında doğrudan referans alınabilir."
            ),
        )
    if (w <= 0.30 and m <= 1.00) or (w <= 0.25):
        return ReliabilityAssessment(
            label="Orta Güvenilirlik",
            level="medium",
            wape_pooled=w,
            mase_fold_mean=m,
            plain_explanation=(
                "Geçmiş testlerde kabul edilebilir doğruluk göstermiştir; "
                "planlama yaparken Temkinli ve Yüksek Talep senaryo bandının birlikte değerlendirilmesi önerilir."
            ),
        )
    return ReliabilityAssessment(
        label="Düşük Güvenilirlik",
        level="low",
        wape_pooled=w,
        mase_fold_mean=m,
        plain_explanation=(
            "Geçmiş dönemlerde talep oynaklığı yüksektir. "
            "Sipariş kararlarında güvenlik stoğu ve manuel saha kontrolü önerilir."
        ),
    )


class ForecastService:
    """Aşama 3 ve Aşama 4 çıktıları üzerinden çalışan merkezi tahmin servisi."""

    def __init__(self, project_root: Path = PROJECT_ROOT) -> None:
        self.project_root = Path(project_root)
        self.clean_path = self.project_root / "data" / "processed" / "clean_daily_demand.parquet"
        self.results_path = self.project_root / "data" / "processed" / "benchmark_results.csv"
        self.preds_path = self.project_root / "data" / "processed" / "benchmark_predictions.parquet"

        self.clean_df = pd.read_parquet(self.clean_path)
        self.clean_df["date"] = pd.to_datetime(self.clean_df["date"])
        self.results_df = pd.read_csv(self.results_path)
        self.preds_df = pd.read_parquet(self.preds_path)
        self.preds_df["date"] = pd.to_datetime(self.preds_df["date"])

    @property
    def products(self) -> List[str]:
        return sorted(self.clean_df["product_id"].unique().tolist())

    @property
    def horizons(self) -> List[int]:
        return sorted(int(h) for h in self.results_df["horizon"].unique().tolist())

    def get_unit_weight(self, product_id: str) -> float:
        sub = self.clean_df.loc[self.clean_df["product_id"] == product_id, "unit_weight_kg"]
        if sub.empty:
            raise ValueError(f"Bilinmeyen ürün: {product_id}")
        return float(sub.iloc[0])

    def get_best_model_row(self, product_id: str, horizon: int) -> pd.Series:
        sub = self.results_df.loc[
            (self.results_df["product_id"] == product_id) & (self.results_df["horizon"] == int(horizon))
        ]
        if sub.empty:
            raise ValueError(f"Benchmark sonucu bulunamadı: product_id={product_id}, horizon={horizon}")
        return sub.sort_values(["wape_pooled", "mase_fold_mean"], ascending=True).iloc[0]

    def get_model_row(self, product_id: str, horizon: int, model_name: str) -> pd.Series:
        sub = self.results_df.loc[
            (self.results_df["product_id"] == product_id)
            & (self.results_df["horizon"] == int(horizon))
            & (self.results_df["model"] == model_name)
        ]
        if sub.empty:
            raise ValueError(
                f"Benchmark sonucu bulunamadı: product_id={product_id}, horizon={horizon}, model={model_name}"
            )
        return sub.iloc[0]

    def get_empirical_residual_quantiles(
        self, product_id: str, model_name: str, horizon: int
    ) -> Tuple[float, float]:
        sub = self.preds_df.loc[
            (self.preds_df["product_id"] == product_id)
            & (self.preds_df["model"] == model_name)
            & (self.preds_df["horizon"] == int(horizon))
        ]
        if sub.empty:
            return 0.0, 0.0
        residuals = (sub["y_true"] - sub["y_pred"]).to_numpy(dtype=float)
        q10 = float(np.percentile(residuals, 10))
        q90 = float(np.percentile(residuals, 90))
        return q10, q90

    def _fit_predict_future_kg(
        self,
        product_df: pd.DataFrame,
        model_name: str,
        horizon: int,
    ) -> Tuple[pd.DatetimeIndex, np.ndarray]:
        df = product_df.sort_values("date").reset_index(drop=True).copy()
        last_date = pd.Timestamp(df["date"].max())
        future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=horizon, freq="D")
        y_train = df["demand_kg"].to_numpy(dtype=float)

        if model_name == "Naive":
            preds = NaiveModel().fit_predict(y_train, horizon=horizon)
        elif model_name == "SeasonalNaive_7":
            preds = SeasonalNaiveModel(season_length=7).fit_predict(y_train, horizon=horizon)
        elif model_name == "MovingAverage_7":
            preds = MovingAverageModel(window=7).fit_predict(y_train, horizon=horizon)
        elif model_name == "HoltWinters_Add7":
            preds = HoltWintersAdditiveModel(seasonal_periods=7).fit_predict(y_train, horizon=horizon)
        elif model_name == "SARIMA_Weekly":
            preds = SarimaWeeklyModel().fit_predict(y_train, horizon=horizon)
        elif model_name in ("RandomForest_Direct", "XGBoost_Direct"):
            future_stub = pd.DataFrame(
                {
                    "date": future_dates,
                    "product_id": df["product_id"].iloc[0],
                    "demand_kg": np.nan,
                    "raw_demand_kg": np.nan,
                    "points_of_distribution": np.nan,
                    "returns_ratio": np.nan,
                    "is_holiday_closed": 0,
                    "was_negative_net_sales": 0,
                    "unit_weight_kg": float(df["unit_weight_kg"].iloc[0]),
                }
            )
            extended = pd.concat([df, future_stub], ignore_index=True)
            feat_df, feat_cols = build_features_for_product(extended, horizon=horizon)
            train_f = feat_df.loc[feat_df["date"] <= last_date]
            test_f = feat_df.loc[feat_df["date"] > last_date]

            if model_name == "RandomForest_Direct":
                preds = RandomForestDirectModel().fit_predict(train_f, test_f, feat_cols)
            else:
                preds = XGBoostDirectModel().fit_predict(train_f, test_f, feat_cols)
        else:
            raise ValueError(f"Desteklenmeyen model adı: {model_name}")

        preds = np.clip(np.nan_to_num(np.asarray(preds, dtype=float), nan=0.0), 0.0, None)
        return future_dates, preds

    def forecast(
        self,
        product_id: str,
        horizon: int,
        model_name: Optional[str] = None,
        unit_mode: str = "kg",
        history_days: int = 60,
    ) -> ForecastResult:
        """Seçilen ürün ve ufuk için geleceğe dönük tahmin, senaryo aralıkları ve güvenilirlik döndürür."""
        if unit_mode not in ("kg", "unit"):
            raise ValueError(f"unit_mode 'kg' veya 'unit' olmalıdır, verilen: {unit_mode}")

        if model_name is None:
            metric_row = self.get_best_model_row(product_id, horizon)
            chosen_model = str(metric_row["model"])
            selection_mode = "auto"
        else:
            metric_row = self.get_model_row(product_id, horizon, model_name)
            chosen_model = model_name
            selection_mode = "manual"

        pdf = self.clean_df.loc[self.clean_df["product_id"] == product_id].sort_values("date").copy()
        unit_weight = float(pdf["unit_weight_kg"].iloc[0])

        future_dates, expected_kg = self._fit_predict_future_kg(pdf, chosen_model, int(horizon))
        q10_kg, q90_kg = self.get_empirical_residual_quantiles(product_id, chosen_model, int(horizon))

        # Güvenli sıralı senaryo aralıkları: 0 <= Temkinli <= Beklenen <= Yüksek
        conservative_kg = np.maximum(0.0, np.minimum(expected_kg, expected_kg + q10_kg))
        high_kg = np.maximum(expected_kg, expected_kg + q90_kg)

        divisor = 1.0 if unit_mode == "kg" else unit_weight
        unit_label = "kg" if unit_mode == "kg" else "Tahmini Adet"
        unit_note: Optional[str] = None
        if unit_mode == "unit":
            if product_id == "product_7":
                unit_note = (
                    "Not: product_7 için tahmini adet dönüşümü 0,22 kg/adet birim ağırlığı ile hesaplanmıştır."
                )
            else:
                unit_note = (
                    f"Not: {product_id} için tahmini adet dönüşümü {unit_weight:.2f} kg/adet birim ağırlığı ile hesaplanmıştır."
                )

        expected_disp = expected_kg / divisor
        conservative_disp = conservative_kg / divisor
        high_disp = high_kg / divisor

        forecast_df = pd.DataFrame(
            {
                "date": future_dates,
                "day_name": [DOW_TR_FULL[d.dayofweek] for d in future_dates],
                "conservative": np.round(conservative_disp, 2),
                "expected": np.round(expected_disp, 2),
                "high": np.round(high_disp, 2),
            }
        )

        hist_tail = pdf.tail(history_days).copy()
        hist_tail["demand_display"] = np.round(hist_tail["demand_kg"] / divisor, 2)

        prev_period_kg = float(pdf.tail(int(horizon))["demand_kg"].sum())
        prev_period_disp = prev_period_kg / divisor
        total_expected = float(np.sum(expected_disp))
        total_conservative = float(np.sum(conservative_disp))
        total_high = float(np.sum(high_disp))
        pct_change = (
            ((total_expected - prev_period_disp) / prev_period_disp * 100.0)
            if prev_period_disp > 0
            else 0.0
        )

        peak_idx = int(np.argmax(expected_disp))
        peak_date = pd.Timestamp(future_dates[peak_idx])
        peak_day_name = DOW_TR_FULL[peak_date.dayofweek]
        peak_value = float(expected_disp[peak_idx])

        reliability = classify_reliability(
            wape_pooled=float(metric_row["wape_pooled"]),
            mase_fold_mean=float(metric_row["mase_fold_mean"]),
        )

        return ForecastResult(
            product_id=product_id,
            horizon=int(horizon),
            model_name=chosen_model,
            selection_mode=selection_mode,
            unit_mode=unit_mode,
            unit_label=unit_label,
            unit_weight_kg=unit_weight,
            unit_note=unit_note,
            forecast_df=forecast_df,
            history_df=hist_tail[["date", "demand_kg", "demand_display"]],
            total_expected=round(total_expected, 2),
            total_conservative=round(total_conservative, 2),
            total_high=round(total_high, 2),
            peak_date=peak_date,
            peak_day_name=peak_day_name,
            peak_value=round(peak_value, 2),
            prev_period_total=round(prev_period_disp, 2),
            pct_change_vs_prev=round(pct_change, 2),
            q10_residual_kg=round(q10_kg, 2),
            q90_residual_kg=round(q90_kg, 2),
            reliability=reliability,
        )

    def render_markdown_summary(self, result: ForecastResult, include_technical: bool = False) -> str:
        """İndirilebilir özet Markdown raporu üretir."""
        lines = [
            "# Talep Tahmini ve Analitik Arayüz Sistemi – Talep Tahmin Özeti",
            "",
            f"- **Ürün:** `{result.product_id}`",
            f"- **Tahmin Süresi:** {result.horizon} gün (`{result.forecast_df['date'].min().strftime('%Y-%m-%d')}` – `{result.forecast_df['date'].max().strftime('%Y-%m-%d')}`)",
            f"- **Gösterim Birimi:** {result.unit_label}",
            f"- **Beklenen Toplam Talep:** {result.total_expected:,.2f} {result.unit_label}",
            f"- **Senaryo Aralığı (Toplam):** {result.total_conservative:,.2f} – {result.total_high:,.2f} {result.unit_label}",
            f"- **Önceki {result.horizon} Güne Göre Değişim:** {result.pct_change_vs_prev:+.2f}%",
            f"- **En Yoğun Gün:** {result.peak_date.strftime('%Y-%m-%d')} ({result.peak_day_name}) — {result.peak_value:,.2f} {result.unit_label}",
            f"- **Tahmin Güvenilirliği:** {result.reliability.label} — {result.reliability.plain_explanation}",
        ]
        if result.unit_note:
            lines.append(f"- **Birim Dönüşüm Notu:** {result.unit_note}")
        if include_technical:
            lines.extend(
                [
                    "",
                    "## Teknik Detaylar",
                    f"- **Kullanılan Model:** `{result.model_name}` ({'Otomatik En İyi' if result.selection_mode == 'auto' else 'Manuel Seçim'})",
                    f"- **Pooled WAPE:** {result.reliability.wape_pooled * 100:.2f}%",
                    f"- **Fold Ort. MASE:** {result.reliability.mase_fold_mean:.3f}",
                    f"- **Ampirik Artık Yüzdelikleri (kg):** q10 = {result.q10_residual_kg:+.2f}, q90 = {result.q90_residual_kg:+.2f}",
                ]
            )

        lines.extend(
            [
                "",
                "## Günlük Tahmin ve Senaryo Tablosu",
                "",
                f"| Tarih | Gün | Temkinli ({result.unit_label}) | Beklenen ({result.unit_label}) | Yüksek Talep ({result.unit_label}) |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for _, r in result.forecast_df.iterrows():
            lines.append(
                f"| {r['date'].strftime('%Y-%m-%d')} | {r['day_name']} | "
                f"{r['conservative']:,.2f} | {r['expected']:,.2f} | {r['high']:,.2f} |"
            )
        lines.append("")
        return "\n".join(lines)
