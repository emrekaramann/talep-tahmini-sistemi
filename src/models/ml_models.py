"""
Makine öğrenmesi tabanlı tahmin modelleri: Random Forest ve XGBoost.

Strateji: Direct Horizon-Safe Multi-Step Forecasting
----------------------------------------------------
Her `horizon` (7, 14, 28 gün) için öznitelikler `build_features_for_product(df, horizon)` ile
üretilir. Bu matriste hedef değişken ve tüm dışsal değişkenler en az `horizon` gün geriye
kaydırıldığı için test penceresindeki [t0 + 1, ..., t0 + horizon] hiçbir gerçek gözlem modele
sızmaz. Eğitim satırlarında yalnızca `train_end_date` ve öncesindeki gözlemler kullanılır.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.models.baselines import _clip_non_negative


class RandomForestDirectModel:
    """Sızıntısız ve düzenlileştirilmiş (regularized) direct multi-step Random Forest modeli."""

    name = "RandomForest_Direct"

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 5,
        min_samples_leaf: int = 10,
        max_features: float = 0.7,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit_predict(
        self,
        train_feat_df: pd.DataFrame,
        test_feat_df: pd.DataFrame,
        feature_cols: List[str],
    ) -> np.ndarray:
        # Lag penceresi dolmamış ilk satırları (demand_lag_* NaN) eğitimden çıkar
        lag_cols = [c for c in feature_cols if c.startswith("demand_lag_") or c.startswith("demand_roll_")]
        train_valid = train_feat_df.dropna(subset=lag_cols + ["demand_kg"])

        X_train = train_valid[feature_cols]
        y_train = train_valid["demand_kg"].to_numpy(dtype=float)
        X_test = test_feat_df[feature_cols]

        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=self.n_estimators,
                        max_depth=self.max_depth,
                        min_samples_leaf=self.min_samples_leaf,
                        max_features=self.max_features,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        return _clip_non_negative(preds)


class XGBoostDirectModel:
    """Sızıntısız ve düzenlileştirilmiş (regularized) direct multi-step XGBoost modeli."""

    name = "XGBoost_Direct"

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 3,
        learning_rate: float = 0.03,
        min_child_weight: int = 10,
        reg_lambda: float = 5.0,
        reg_alpha: float = 1.0,
        subsample: float = 0.75,
        colsample_bytree: float = 0.75,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.reg_alpha = reg_alpha
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state

    def fit_predict(
        self,
        train_feat_df: pd.DataFrame,
        test_feat_df: pd.DataFrame,
        feature_cols: List[str],
    ) -> np.ndarray:
        lag_cols = [c for c in feature_cols if c.startswith("demand_lag_") or c.startswith("demand_roll_")]
        train_valid = train_feat_df.dropna(subset=lag_cols + ["demand_kg"])

        X_train = train_valid[feature_cols]
        y_train = train_valid["demand_kg"].to_numpy(dtype=float)
        X_test = test_feat_df[feature_cols]

        model = XGBRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            random_state=self.random_state,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        return _clip_non_negative(preds)
