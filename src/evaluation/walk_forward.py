"""Expanding Window Walk-Forward doğrulama motoru."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.evaluation.metrics import compute_all_metrics, mae, mase, rmse, wape
from src.features.engineering import build_features_for_product
from src.models.baselines import MovingAverageModel, NaiveModel, SeasonalNaiveModel
from src.models.ml_models import RandomForestDirectModel, XGBoostDirectModel
from src.models.statistical import HoltWintersAdditiveModel, SarimaWeeklyModel

DEFAULT_INITIAL_TRAIN_END = "2021-12-31"
DEFAULT_N_FOLDS = 12
DEFAULT_STEP_DAYS = 28
DEFAULT_HORIZONS: Tuple[int, ...] = (7, 14, 28)


@dataclass(frozen=True)
class WalkForwardFold:
    fold_id: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_walk_forward_folds(
    dates: Sequence[pd.Timestamp] | pd.Series,
    initial_train_end: str = DEFAULT_INITIAL_TRAIN_END,
    n_folds: int = DEFAULT_N_FOLDS,
    step_days: int = DEFAULT_STEP_DAYS,
    max_horizon: int = 28,
) -> List[WalkForwardFold]:
    """
    Kronolojik Expanding Window fold sınırlarını üretir.
    Her fold'da train_end < test_start garanti edilir.
    """
    dts = pd.Series(pd.to_datetime(dates)).sort_values().reset_index(drop=True)
    min_date = dts.iloc[0]
    max_date = dts.iloc[-1]
    base_train_end = pd.Timestamp(initial_train_end)

    folds: List[WalkForwardFold] = []
    for k in range(n_folds):
        train_end = base_train_end + pd.Timedelta(days=k * step_days)
        test_start = train_end + pd.Timedelta(days=1)
        test_end = test_start + pd.Timedelta(days=max_horizon - 1)
        if test_end > max_date:
            raise ValueError(
                f"Fold {k + 1} test_end ({test_end.date()}) veri sonunu ({max_date.date()}) aşıyor."
            )
        folds.append(
            WalkForwardFold(
                fold_id=k + 1,
                train_start=min_date,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
    return folds


def run_walk_forward_for_product(
    product_df: pd.DataFrame,
    horizons: Tuple[int, ...] = DEFAULT_HORIZONS,
    n_folds: int = DEFAULT_N_FOLDS,
    step_days: int = DEFAULT_STEP_DAYS,
    initial_train_end: str = DEFAULT_INITIAL_TRAIN_END,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Tek bir ürün için 7 modeli tüm fold ve ufuklarda çalıştırır.

    Döndürür
    --------
    (summary_results_df, predictions_df)
    """
    df = product_df.sort_values("date").reset_index(drop=True).copy()
    df["date"] = pd.to_datetime(df["date"])
    product_id = str(df["product_id"].iloc[0])
    max_h = max(horizons)

    folds = generate_walk_forward_folds(
        df["date"],
        initial_train_end=initial_train_end,
        n_folds=n_folds,
        step_days=step_days,
        max_horizon=max_h,
    )

    univariate_models = [
        NaiveModel(),
        SeasonalNaiveModel(season_length=7),
        MovingAverageModel(window=7),
        HoltWintersAdditiveModel(seasonal_periods=7),
        SarimaWeeklyModel(),
    ]
    ml_models = [
        RandomForestDirectModel(),
        XGBoostDirectModel(),
    ]

    # Öznitelik matrislerini her ufuk için bir kez önceden hesapla (sızıntısız: shift >= h)
    feat_cache: Dict[int, Tuple[pd.DataFrame, List[str]]] = {
        h: build_features_for_product(df, horizon=h) for h in horizons
    }

    fold_metric_rows: List[Dict[str, object]] = []
    prediction_rows: List[Dict[str, object]] = []

    for fold in folds:
        train_mask = df["date"] <= fold.train_end
        test_mask_full = (df["date"] >= fold.test_start) & (df["date"] <= fold.test_end)

        y_train = df.loc[train_mask, "demand_kg"].to_numpy(dtype=float)
        test_dates_full = df.loc[test_mask_full, "date"].to_numpy()
        y_test_full = df.loc[test_mask_full, "demand_kg"].to_numpy(dtype=float)

        # 1. Tek değişkenli modeller (max_h gün için bir kez eğitilip h'ye kesilir)
        for model in univariate_models:
            t0 = time.perf_counter()
            preds_full = model.fit_predict(y_train, horizon=max_h)
            elapsed = time.perf_counter() - t0

            for h in horizons:
                yt_h = y_test_full[:h]
                yp_h = preds_full[:h]
                m = compute_all_metrics(yt_h, yp_h, y_train=y_train, season_length=7)
                fold_metric_rows.append(
                    {
                        "product_id": product_id,
                        "model": model.name,
                        "horizon": h,
                        "fold_id": fold.fold_id,
                        "mae": m["mae"],
                        "rmse": m["rmse"],
                        "wape": m["wape"],
                        "mase": m["mase"],
                        "fit_predict_sec": elapsed,
                    }
                )
                for step_i in range(h):
                    prediction_rows.append(
                        {
                            "product_id": product_id,
                            "model": model.name,
                            "horizon": h,
                            "fold_id": fold.fold_id,
                            "train_end": fold.train_end,
                            "date": pd.Timestamp(test_dates_full[step_i]),
                            "step": step_i + 1,
                            "y_true": float(yt_h[step_i]),
                            "y_pred": float(yp_h[step_i]),
                        }
                    )

        # 2. ML modelleri (Direct Horizon-Safe: her ufuk h için ayrı model, lag >= h)
        for h in horizons:
            feat_df, feat_cols = feat_cache[h]
            train_f = feat_df.loc[feat_df["date"] <= fold.train_end]
            h_test_end = fold.test_start + pd.Timedelta(days=h - 1)
            test_f = feat_df.loc[(feat_df["date"] >= fold.test_start) & (feat_df["date"] <= h_test_end)]
            yt_h = test_f["demand_kg"].to_numpy(dtype=float)
            td_h = test_f["date"].to_numpy()

            for model in ml_models:
                t0 = time.perf_counter()
                yp_h = model.fit_predict(train_f, test_f, feat_cols)
                elapsed = time.perf_counter() - t0

                m = compute_all_metrics(yt_h, yp_h, y_train=y_train, season_length=7)
                fold_metric_rows.append(
                    {
                        "product_id": product_id,
                        "model": model.name,
                        "horizon": h,
                        "fold_id": fold.fold_id,
                        "mae": m["mae"],
                        "rmse": m["rmse"],
                        "wape": m["wape"],
                        "mase": m["mase"],
                        "fit_predict_sec": elapsed,
                    }
                )
                for step_i in range(h):
                    prediction_rows.append(
                        {
                            "product_id": product_id,
                            "model": model.name,
                            "horizon": h,
                            "fold_id": fold.fold_id,
                            "train_end": fold.train_end,
                            "date": pd.Timestamp(td_h[step_i]),
                            "step": step_i + 1,
                            "y_true": float(yt_h[step_i]),
                            "y_pred": float(yp_h[step_i]),
                        }
                    )

    fold_df = pd.DataFrame(fold_metric_rows)
    pred_df = pd.DataFrame(prediction_rows)

    # Pooled MASE için başlangıç eğitim serisi (2020-2021) Seasonal Naive-7 ölçeği
    y_init_train = df.loc[df["date"] <= pd.Timestamp(initial_train_end), "demand_kg"].to_numpy(dtype=float)

    summary_rows: List[Dict[str, object]] = []
    for (pid, mname, h), grp_f in fold_df.groupby(["product_id", "model", "horizon"], sort=False):
        grp_p = pred_df.loc[
            (pred_df["product_id"] == pid) & (pred_df["model"] == mname) & (pred_df["horizon"] == h)
        ]
        yt_all = grp_p["y_true"].to_numpy(dtype=float)
        yp_all = grp_p["y_pred"].to_numpy(dtype=float)

        summary_rows.append(
            {
                "product_id": pid,
                "model": mname,
                "horizon": int(h),
                "n_folds": int(len(grp_f)),
                "mae_fold_mean": round(float(grp_f["mae"].mean()), 4),
                "rmse_fold_mean": round(float(grp_f["rmse"].mean()), 4),
                "wape_fold_mean": round(float(grp_f["wape"].mean()), 6),
                "mase_fold_mean": round(float(grp_f["mase"].mean()), 4),
                "mae_pooled": round(mae(yt_all, yp_all), 4),
                "rmse_pooled": round(rmse(yt_all, yp_all), 4),
                "wape_pooled": round(wape(yt_all, yp_all), 6),
                "mase_pooled": round(mase(yt_all, yp_all, y_train=y_init_train, season_length=7), 4),
                "avg_fit_predict_sec": round(float(grp_f["fit_predict_sec"].mean()), 4),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    return summary_df, pred_df
