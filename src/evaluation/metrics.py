"""Tahmin doğruluk metrikleri: MAE, RMSE, WAPE ve MASE (Seasonal Naive-7 tabanlı)."""

from __future__ import annotations

from typing import Dict

import numpy as np


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error = sum(|y - y_hat|) / sum(|y|)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    denom = float(np.sum(np.abs(yt)))
    if denom == 0.0:
        return float("nan")
    return float(np.sum(np.abs(yt - yp)) / denom)


def mase(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    season_length: int = 7,
) -> float:
    """Seasonal Naive-7 tabanlı Mean Absolute Scaled Error (Hyndman & Koehler, 2006)."""
    ytr = np.asarray(y_train, dtype=float)
    if len(ytr) <= season_length:
        raise ValueError(f"y_train uzunluğu season_length ({season_length}) değerinden büyük olmalıdır.")
    scale = float(np.mean(np.abs(ytr[season_length:] - ytr[:-season_length])))
    if scale == 0.0:
        return float("nan")
    return mae(y_true, y_pred) / scale


def compute_all_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_train: np.ndarray,
    season_length: int = 7,
) -> Dict[str, float]:
    return {
        "mae": mae(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "wape": wape(y_true, y_pred),
        "mase": mase(y_true, y_pred, y_train=y_train, season_length=season_length),
    }
