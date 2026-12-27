"""Aşama 4: Veri sızıntısı, kronolojik bölme, metrik doğruluğu ve model çıktı testleri."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import mae, mase, rmse, wape
from src.evaluation.walk_forward import generate_walk_forward_folds
from src.features.engineering import build_features_for_product
from src.models.baselines import MovingAverageModel, NaiveModel, SeasonalNaiveModel
from src.models.ml_models import RandomForestDirectModel, XGBoostDirectModel
from src.models.statistical import HoltWintersAdditiveModel, SarimaWeeklyModel


@pytest.fixture(scope="module")
def sample_product_df() -> pd.DataFrame:
    pq_path = PROJECT_ROOT / "data" / "processed" / "clean_daily_demand.parquet"
    df = pd.read_parquet(pq_path)
    df["date"] = pd.to_datetime(df["date"])
    return df.loc[df["product_id"] == "product_1"].sort_values("date").reset_index(drop=True)


def test_walk_forward_folds_strictly_chronological(sample_product_df: pd.DataFrame) -> None:
    folds = generate_walk_forward_folds(
        sample_product_df["date"],
        initial_train_end="2021-12-31",
        n_folds=12,
        step_days=28,
        max_horizon=28,
    )
    assert len(folds) == 12
    prev_train_end = None
    for f in folds:
        assert f.train_start < f.train_end
        assert f.train_end < f.test_start, f"Fold {f.fold_id}: train_end >= test_start!"
        assert (f.test_start - f.train_end).days == 1
        assert (f.test_end - f.test_start).days == 27  # 28 gün
        if prev_train_end is not None:
            assert f.train_end > prev_train_end  # Expanding window
        prev_train_end = f.train_end


@pytest.mark.parametrize("horizon", [7, 14, 28])
def test_feature_matrix_zero_future_leakage(sample_product_df: pd.DataFrame, horizon: int) -> None:
    """
    Test penceresindeki (t0+1 .. t0+h) demand_kg, POD ve returns_ratio değerleri
    aşırı bozulduğunda bile test öznitelik matrisi (X_test) birebir aynı kalmalıdır.
    """
    t0 = pd.Timestamp("2021-12-31")
    test_end = t0 + pd.Timedelta(days=horizon)
    test_mask = (sample_product_df["date"] > t0) & (sample_product_df["date"] <= test_end)

    orig_feat, feat_cols = build_features_for_product(sample_product_df, horizon=horizon)

    mutated = sample_product_df.copy()
    mutated.loc[test_mask, "demand_kg"] = 999999.0
    mutated.loc[test_mask, "points_of_distribution"] = 888888.0
    mutated.loc[test_mask, "returns_ratio"] = 777.0

    mut_feat, _ = build_features_for_product(mutated, horizon=horizon)

    x_orig = orig_feat.loc[test_mask, feat_cols].reset_index(drop=True)
    x_mut = mut_feat.loc[test_mask, feat_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(x_orig, x_mut, check_exact=True)


def test_metrics_exact_on_synthetic_series() -> None:
    y_train = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 12.0, 22.0, 32.0, 42.0, 52.0, 62.0, 72.0])
    # Seasonal naive-7 in-sample diffs are all |+2.0| => scale = 2.0
    y_true = np.array([100.0, 200.0, 300.0, 400.0])
    y_pred = np.array([110.0, 190.0, 310.0, 390.0])  # all abs errors = 10.0

    assert mae(y_true, y_pred) == pytest.approx(10.0)
    assert rmse(y_true, y_pred) == pytest.approx(10.0)
    assert wape(y_true, y_pred) == pytest.approx(40.0 / 1000.0)
    assert mase(y_true, y_pred, y_train=y_train, season_length=7) == pytest.approx(10.0 / 2.0)


@pytest.mark.parametrize("horizon", [7, 14, 28])
def test_all_seven_models_output_valid_non_negative(sample_product_df: pd.DataFrame, horizon: int) -> None:
    train_end = pd.Timestamp("2021-12-31")
    test_start = train_end + pd.Timedelta(days=1)
    test_end = test_start + pd.Timedelta(days=horizon - 1)

    y_train = sample_product_df.loc[sample_product_df["date"] <= train_end, "demand_kg"].to_numpy(dtype=float)

    univariate_models = [
        NaiveModel(),
        SeasonalNaiveModel(season_length=7),
        MovingAverageModel(window=7),
        HoltWintersAdditiveModel(seasonal_periods=7),
        SarimaWeeklyModel(maxiter=25),
    ]
    for model in univariate_models:
        preds = model.fit_predict(y_train, horizon=horizon)
        assert len(preds) == horizon, f"{model.name} uzunluğu hatalı"
        assert np.all(np.isfinite(preds)), f"{model.name} NaN/Inf üretti"
        assert np.all(preds >= 0.0), f"{model.name} negatif tahmin üretti"

    feat_df, feat_cols = build_features_for_product(sample_product_df, horizon=horizon)
    train_f = feat_df.loc[feat_df["date"] <= train_end]
    test_f = feat_df.loc[(feat_df["date"] >= test_start) & (feat_df["date"] <= test_end)]

    for model in [
        RandomForestDirectModel(n_estimators=20, max_depth=8),
        XGBoostDirectModel(n_estimators=20, max_depth=4),
    ]:
        preds = model.fit_predict(train_f, test_f, feat_cols)
        assert len(preds) == horizon, f"{model.name} uzunluğu hatalı"
        assert np.all(np.isfinite(preds)), f"{model.name} NaN/Inf üretti"
        assert np.all(preds >= 0.0), f"{model.name} negatif tahmin üretti"
