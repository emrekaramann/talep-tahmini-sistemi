"""Temel (baseline) zaman serisi tahmin modelleri: Naive, Seasonal Naive (7), Moving Average (7)."""

from __future__ import annotations

import numpy as np


def _clip_non_negative(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(arr, 0.0, None)


class NaiveModel:
    """Son gözlenen eğitim değerini tüm ufuk boyunca tekrarlar."""

    name = "Naive"

    def fit_predict(self, y_train: np.ndarray, horizon: int) -> np.ndarray:
        y = np.asarray(y_train, dtype=float)
        if len(y) == 0:
            raise ValueError("y_train boş olamaz.")
        preds = np.full(horizon, y[-1], dtype=float)
        return _clip_non_negative(preds)


class SeasonalNaiveModel:
    """Son `season_length` (varsayılan 7) günlük döngüyü tekrarlar."""

    name = "SeasonalNaive_7"

    def __init__(self, season_length: int = 7) -> None:
        self.season_length = season_length

    def fit_predict(self, y_train: np.ndarray, horizon: int) -> np.ndarray:
        y = np.asarray(y_train, dtype=float)
        if len(y) < self.season_length:
            raise ValueError(f"y_train en az {self.season_length} gözlem içermelidir.")
        pattern = y[-self.season_length :]
        reps = int(np.ceil(horizon / self.season_length))
        preds = np.tile(pattern, reps)[:horizon]
        return _clip_non_negative(preds)


class MovingAverageModel:
    """Son `window` (varsayılan 7) günlük ortalamayı ufuk boyunca tahmin olarak verir."""

    name = "MovingAverage_7"

    def __init__(self, window: int = 7) -> None:
        self.window = window

    def fit_predict(self, y_train: np.ndarray, horizon: int) -> np.ndarray:
        y = np.asarray(y_train, dtype=float)
        if len(y) == 0:
            raise ValueError("y_train boş olamaz.")
        w = min(self.window, len(y))
        mean_val = float(np.mean(y[-w:]))
        preds = np.full(horizon, mean_val, dtype=float)
        return _clip_non_negative(preds)
