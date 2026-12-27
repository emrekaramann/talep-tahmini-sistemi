"""İstatistiksel zaman serisi modelleri: Holt-Winters Additive (7) ve SARIMA (haftalık mevsimsellik)."""

from __future__ import annotations

import warnings

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.models.baselines import SeasonalNaiveModel, _clip_non_negative


class HoltWintersAdditiveModel:
    """Haftalık mevsimsellikli (seasonal_periods=7) toplamsal Holt-Winters modeli."""

    name = "HoltWinters_Add7"

    def __init__(self, seasonal_periods: int = 7, damped_trend: bool = True) -> None:
        self.seasonal_periods = seasonal_periods
        self.damped_trend = damped_trend

    def fit_predict(self, y_train: np.ndarray, horizon: int) -> np.ndarray:
        y = np.asarray(y_train, dtype=float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ExponentialSmoothing(
                    y,
                    trend="add",
                    damped_trend=self.damped_trend,
                    seasonal="add",
                    seasonal_periods=self.seasonal_periods,
                    initialization_method="estimated",
                )
                fitted = model.fit(optimized=True)
                preds = fitted.forecast(horizon)
                if np.any(~np.isfinite(preds)):
                    raise ValueError("Holt-Winters sonlu olmayan tahmin üretti.")
                return _clip_non_negative(preds)
        except Exception:
            return SeasonalNaiveModel(self.seasonal_periods).fit_predict(y, horizon)


class SarimaWeeklyModel:
    """Haftalık mevsimsellikli SARIMA(1,0,1)(1,1,1,7) modeli."""

    name = "SARIMA_Weekly"

    def __init__(
        self,
        order: tuple[int, int, int] = (1, 0, 1),
        seasonal_order: tuple[int, int, int, int] = (1, 1, 1, 7),
        maxiter: int = 50,
    ) -> None:
        self.order = order
        self.seasonal_order = seasonal_order
        self.maxiter = maxiter

    def fit_predict(self, y_train: np.ndarray, horizon: int) -> np.ndarray:
        y = np.asarray(y_train, dtype=float)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = SARIMAX(
                    y,
                    order=self.order,
                    seasonal_order=self.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                )
                fitted = model.fit(disp=False, maxiter=self.maxiter)
                preds = fitted.forecast(steps=horizon)
                if np.any(~np.isfinite(preds)):
                    raise ValueError("SARIMA sonlu olmayan tahmin üretti.")
                return _clip_non_negative(preds)
        except Exception:
            return SeasonalNaiveModel(7).fit_predict(y, horizon)
