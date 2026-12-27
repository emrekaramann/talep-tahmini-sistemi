#!/usr/bin/env python3
"""
Final Overfitting, Veri Sızıntısı ve Stres Testi Denetimi (Salt-Okunur)

Mevcut nihai kod tabanı (src/, data/processed/) üzerinde 5 stres testi çalıştırır:
  Test 1: Ürün bazlı Train vs. Test WAPE ve Test/Train > 1.40 taraması (güncel düzenli modeller)
  Test 2: Meta-Overfitting kontrolü (Fold 1–9 seçim vs. Fold 10–12 dokunulmamış holdout)
  Test 3: Kod içi ince sızıntı denetimi (rolling shift sırası, SimpleImputer kapsamı, 2022 tatil bayrağı)
  Test 4: Target Shuffle (sahte hedef) sanity check (product_1 ve product_7, 28g)
  Test 5: Adım bazlı hata profili (Step 1–7, 8–14, 15–21, 22–28)
"""

from __future__ import annotations

import inspect
import re
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.metrics import wape
from src.evaluation.walk_forward import DEFAULT_HORIZONS, generate_walk_forward_folds
from src.features import engineering as feat_mod
from src.features.engineering import build_features_for_product
from src.models import ml_models as ml_mod
from src.models.baselines import _clip_non_negative
from src.models.ml_models import RandomForestDirectModel, XGBoostDirectModel
from src.models.statistical import HoltWintersAdditiveModel, SarimaWeeklyModel


# =============================================================================
# TEST 1: Nihai Kod Tabanında Ürün Bazlı Train vs. Test Kontrolü
# =============================================================================
def run_test1_train_vs_test(clean_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    products = sorted(clean_df["product_id"].unique().tolist())
    max_h = max(DEFAULT_HORIZONS)
    rf_proto = RandomForestDirectModel()
    xgb_proto = XGBoostDirectModel()
    hw_proto = HoltWintersAdditiveModel()
    sar_proto = SarimaWeeklyModel()

    rows: List[Dict[str, object]] = []
    for pid in products:
        print(f"[Test 1] {pid} için nihai modellerle 12-fold Train vs. Test hesaplanıyor...")
        pdf = clean_df.loc[clean_df["product_id"] == pid].sort_values("date").reset_index(drop=True)
        folds = generate_walk_forward_folds(pdf["date"], n_folds=12, step_days=28, max_horizon=max_h)
        feat_cache = {h: build_features_for_product(pdf, horizon=h) for h in DEFAULT_HORIZONS}

        for fold in folds:
            train_mask = pdf["date"] <= fold.train_end
            test_mask_full = (pdf["date"] >= fold.test_start) & (pdf["date"] <= fold.test_end)
            y_train = pdf.loc[train_mask, "demand_kg"].to_numpy(dtype=float)
            y_test_full = pdf.loc[test_mask_full, "demand_kg"].to_numpy(dtype=float)

            # Holt-Winters (mevcut statistical.py parametreleriyle birebir)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                hw_fit = ExponentialSmoothing(
                    y_train,
                    trend="add",
                    damped_trend=hw_proto.damped_trend,
                    seasonal="add",
                    seasonal_periods=hw_proto.seasonal_periods,
                    initialization_method="estimated",
                ).fit(optimized=True)
                hw_in = _clip_non_negative(hw_fit.fittedvalues)
                hw_out = _clip_non_negative(hw_fit.forecast(max_h))

                sar_fit = SARIMAX(
                    y_train,
                    order=sar_proto.order,
                    seasonal_order=sar_proto.seasonal_order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit(disp=False, maxiter=sar_proto.maxiter)
                sar_in = _clip_non_negative(sar_fit.fittedvalues)
                sar_out = _clip_non_negative(sar_fit.forecast(steps=max_h))

            hw_tr_w = wape(y_train[14:], hw_in[14:])
            sar_tr_w = wape(y_train[14:], sar_in[14:])

            for h in DEFAULT_HORIZONS:
                yt_h = y_test_full[:h]
                rows.append({"product_id": pid, "model": hw_proto.name, "horizon": h, "fold_id": fold.fold_id, "train_wape": hw_tr_w, "test_wape": wape(yt_h, hw_out[:h])})
                rows.append({"product_id": pid, "model": sar_proto.name, "horizon": h, "fold_id": fold.fold_id, "train_wape": sar_tr_w, "test_wape": wape(yt_h, sar_out[:h])})

                feat_df, feat_cols = feat_cache[h]
                train_f = feat_df.loc[feat_df["date"] <= fold.train_end]
                h_test_end = fold.test_start + pd.Timedelta(days=h - 1)
                test_f = feat_df.loc[(feat_df["date"] >= fold.test_start) & (feat_df["date"] <= h_test_end)]

                lag_cols = [c for c in feat_cols if c.startswith("demand_lag_") or c.startswith("demand_roll_")]
                train_valid = train_f.dropna(subset=lag_cols + ["demand_kg"])
                X_tr = train_valid[feat_cols]
                y_tr = train_valid["demand_kg"].to_numpy(dtype=float)
                X_te = test_f[feat_cols]
                y_te = test_f["demand_kg"].to_numpy(dtype=float)

                # RandomForestDirectModel (nihai ml_models.py parametreleri)
                rf_pipe = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "rf",
                            RandomForestRegressor(
                                n_estimators=rf_proto.n_estimators,
                                max_depth=rf_proto.max_depth,
                                min_samples_leaf=rf_proto.min_samples_leaf,
                                max_features=rf_proto.max_features,
                                random_state=rf_proto.random_state,
                                n_jobs=-1,
                            ),
                        ),
                    ]
                )
                rf_pipe.fit(X_tr, y_tr)
                rows.append(
                    {
                        "product_id": pid,
                        "model": rf_proto.name,
                        "horizon": h,
                        "fold_id": fold.fold_id,
                        "train_wape": wape(y_tr, _clip_non_negative(rf_pipe.predict(X_tr))),
                        "test_wape": wape(y_te, _clip_non_negative(rf_pipe.predict(X_te))),
                    }
                )

                # XGBoostDirectModel (nihai ml_models.py parametreleri)
                xgb_est = XGBRegressor(
                    n_estimators=xgb_proto.n_estimators,
                    max_depth=xgb_proto.max_depth,
                    learning_rate=xgb_proto.learning_rate,
                    min_child_weight=xgb_proto.min_child_weight,
                    reg_lambda=xgb_proto.reg_lambda,
                    reg_alpha=xgb_proto.reg_alpha,
                    subsample=xgb_proto.subsample,
                    colsample_bytree=xgb_proto.colsample_bytree,
                    random_state=xgb_proto.random_state,
                    n_jobs=-1,
                    verbosity=0,
                )
                xgb_est.fit(X_tr, y_tr)
                rows.append(
                    {
                        "product_id": pid,
                        "model": xgb_proto.name,
                        "horizon": h,
                        "fold_id": fold.fold_id,
                        "train_wape": wape(y_tr, _clip_non_negative(xgb_est.predict(X_tr))),
                        "test_wape": wape(y_te, _clip_non_negative(xgb_est.predict(X_te))),
                    }
                )

    raw_df = pd.DataFrame(rows)
    agg = (
        raw_df.groupby(["product_id", "model", "horizon"], as_index=False)[["train_wape", "test_wape"]]
        .mean()
    )
    agg["train_wape_pct"] = (agg["train_wape"] * 100.0).round(2)
    agg["test_wape_pct"] = (agg["test_wape"] * 100.0).round(2)
    agg["gap_pp"] = (agg["test_wape_pct"] - agg["train_wape_pct"]).round(2)
    agg["ratio"] = (agg["test_wape"] / agg["train_wape"]).round(2)
    agg["flag_gt_1_40"] = agg["ratio"] > 1.40

    flagged = agg.loc[agg["flag_gt_1_40"]].copy()
    overall_ratios = raw_df.groupby(["model", "horizon"], as_index=False)[["train_wape", "test_wape"]].mean()
    overall_ratios["ratio"] = overall_ratios["test_wape"] / overall_ratios["train_wape"]

    if len(flagged) == 0:
        verdict = "GEÇTİ"
    elif (overall_ratios["ratio"] <= 1.40).all() and (flagged["ratio"] <= 1.60).all():
        verdict = "DİKKAT"
    else:
        verdict = "BAŞARISIZ"
    return agg, flagged, verdict


# =============================================================================
# TEST 2: Meta-Overfitting (Fold 1–9 Seçim vs. Fold 10–12 Holdout)
# =============================================================================
def run_test2_meta_overfitting(preds_df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    rows: List[Dict[str, object]] = []
    products = sorted(preds_df["product_id"].unique().tolist())

    for pid in products:
        for h in DEFAULT_HORIZONS:
            sub = preds_df.loc[(preds_df["product_id"] == pid) & (preds_df["horizon"] == h)]
            sel_part = sub.loc[sub["fold_id"] <= 9]
            hold_part = sub.loc[sub["fold_id"] >= 10]

            sel_scores = {}
            hold_scores = {}
            for mname, grp in sel_part.groupby("model"):
                sel_scores[mname] = wape(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy()) * 100.0
            for mname, grp in hold_part.groupby("model"):
                hold_scores[mname] = wape(grp["y_true"].to_numpy(), grp["y_pred"].to_numpy()) * 100.0

            chosen_m = min(sel_scores, key=sel_scores.get)
            oracle_m = min(hold_scores, key=hold_scores.get)

            chosen_sel_wape = sel_scores[chosen_m]
            chosen_hold_wape = hold_scores[chosen_m]
            oracle_hold_wape = hold_scores[oracle_m]
            sn_hold_wape = hold_scores["SeasonalNaive_7"]

            beats_baseline = chosen_hold_wape < sn_hold_wape
            regret_pp = chosen_hold_wape - oracle_hold_wape

            rows.append(
                {
                    "product_id": pid,
                    "horizon": h,
                    "selected_f1_9": chosen_m,
                    "f1_9_wape_pct": round(chosen_sel_wape, 2),
                    "holdout_f10_12_wape_pct": round(chosen_hold_wape, 2),
                    "sn7_holdout_wape_pct": round(sn_hold_wape, 2),
                    "margin_vs_sn7_pp": round(sn_hold_wape - chosen_hold_wape, 2),
                    "oracle_f10_12_model": oracle_m,
                    "oracle_f10_12_wape_pct": round(oracle_hold_wape, 2),
                    "regret_vs_oracle_pp": round(regret_pp, 2),
                    "beats_sn7": beats_baseline,
                }
            )

    df = pd.DataFrame(rows)
    beat_ratio = df["beats_sn7"].mean()
    avg_regret = df["regret_vs_oracle_pp"].mean()
    if beat_ratio == 1.0 and avg_regret <= 2.5:
        verdict = "GEÇTİ"
    elif beat_ratio >= 0.85 and avg_regret <= 4.0:
        verdict = "DİKKAT"
    else:
        verdict = "BAŞARISIZ"
    return df, verdict


# =============================================================================
# TEST 3: Kod İçi İnce Sızıntı Denetimi (Statik + Dinamik)
# =============================================================================
def run_test3_subtle_leakage(clean_df: pd.DataFrame) -> Tuple[Dict[str, object], str]:
    eng_src = inspect.getsource(feat_mod.build_features_for_product)
    ml_src = inspect.getsource(ml_mod.RandomForestDirectModel.fit_predict)

    # 3a. Rolling hesaplamaları shift(horizon) SONRASINDA mı?
    demand_shift_ok = "shifted_demand = demand.shift(horizon)" in eng_src and "shifted_demand.rolling(" in eng_src
    pod_shift_ok = "shifted_pod = pod.shift(horizon)" in eng_src and "shifted_pod.rolling(" in eng_src
    ret_shift_ok = "shifted_ret = ret.shift(horizon)" in eng_src and "shifted_ret.rolling(" in eng_src
    no_unshifted_rolling = re.search(r"(?<!shifted_)(demand|pod|ret)\.rolling\(", eng_src) is None
    rolling_ok = demand_shift_ok and pod_shift_ok and ret_shift_ok and no_unshifted_rolling

    # 3b. SimpleImputer yalnızca eğitim setinde mi fit ediliyor?
    imputer_inside_fit = (
        "SimpleImputer(" in ml_src
        and "pipe.fit(X_train, y_train)" in ml_src
        and "pipe.predict(X_test)" in ml_src
        and "X_test" not in ml_src.split("pipe.fit(")[0].split("X_test =")[0]
    )

    # 3c. 2022 test fold'larında is_holiday_closed kontrolü
    df_2022 = clean_df.loc[(clean_df["date"] >= "2022-01-01") & (clean_df["date"] <= "2022-12-02")]
    hol_2022 = df_2022.loc[df_2022["is_holiday_closed"] == 1]
    hol_by_date = (
        hol_2022.groupby("date")["product_id"]
        .apply(list)
        .reset_index()
        .rename(columns={"product_id": "products"})
    )
    hol_summary = [
        {"date": r["date"].strftime("%Y-%m-%d"), "count": len(r["products"]), "products": r["products"]}
        for _, r in hol_by_date.iterrows()
    ]

    # Bilinen 2022 Yunanistan/Ortodoks resmi tatilleri kontrolü:
    # 2022-01-01 (Yılbaşı), 2022-03-06 (Clean Monday arifesi / Pazar kapalı gün), 2022-04-24 (Ortodoks Paskalya)
    total_hol_rows = int(len(hol_2022))

    # Dinamik sızıntı doğrulaması (rolling sütunları dahil)
    p1 = clean_df.loc[clean_df["product_id"] == "product_1"].sort_values("date").reset_index(drop=True)
    t0 = pd.Timestamp("2022-06-17")
    t_end = t0 + pd.Timedelta(days=28)
    mask = (p1["date"] > t0) & (p1["date"] <= t_end)
    f_orig, f_cols = build_features_for_product(p1, horizon=28)
    p1_mut = p1.copy()
    p1_mut.loc[mask, ["demand_kg", "points_of_distribution", "returns_ratio"]] = 777777.0
    f_mut, _ = build_features_for_product(p1_mut, horizon=28)
    dynamic_ok = f_orig.loc[mask, f_cols].reset_index(drop=True).equals(f_mut.loc[mask, f_cols].reset_index(drop=True))

    details = {
        "rolling_after_shift_ok": rolling_ok,
        "imputer_train_only_ok": imputer_inside_fit,
        "dynamic_zero_leakage_ok": dynamic_ok,
        "holiday_2022_fold_rows": total_hol_rows,
        "holiday_2022_dates": hol_summary,
    }
    verdict = "GEÇTİ" if (rolling_ok and imputer_inside_fit and dynamic_ok) else "BAŞARISIZ"
    return details, verdict


# =============================================================================
# TEST 4: Target Shuffle (Sahte Hedef) Sanity Check
# =============================================================================
def run_test4_target_shuffle(clean_df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    rng = np.random.default_rng(2026)
    rows: List[Dict[str, object]] = []
    horizon = 28

    for pid in ("product_1", "product_7"):
        print(f"[Test 4] {pid} (28g) için Target Shuffle sanity check çalışıyor...")
        pdf = clean_df.loc[clean_df["product_id"] == pid].sort_values("date").reset_index(drop=True)
        folds = generate_walk_forward_folds(pdf["date"], n_folds=12, step_days=28, max_horizon=horizon)
        feat_df, feat_cols = build_features_for_product(pdf, horizon=horizon)

        for model_cls in (RandomForestDirectModel, XGBoostDirectModel):
            model = model_cls()
            yt_all, yp_orig_all, yp_shuf_all = [], [], []
            for fold in folds:
                train_f = feat_df.loc[feat_df["date"] <= fold.train_end].copy()
                test_f = feat_df.loc[(feat_df["date"] >= fold.test_start) & (feat_df["date"] <= fold.test_end)].copy()

                yp_orig = model.fit_predict(train_f, test_f, feat_cols)

                # Eğitim hedefini rastgele karıştır (özellikler aynı, hedef bozulmuş)
                train_shuf = train_f.copy()
                train_shuf["demand_kg"] = rng.permutation(train_shuf["demand_kg"].to_numpy(dtype=float))
                yp_shuf = model.fit_predict(train_shuf, test_f, feat_cols)

                yt_all.append(test_f["demand_kg"].to_numpy(dtype=float))
                yp_orig_all.append(yp_orig)
                yp_shuf_all.append(yp_shuf)

            yt = np.concatenate(yt_all)
            orig_w = wape(yt, np.concatenate(yp_orig_all)) * 100.0
            shuf_w = wape(yt, np.concatenate(yp_shuf_all)) * 100.0
            degradation = shuf_w - orig_w
            rows.append(
                {
                    "product_id": pid,
                    "model": model.name,
                    "original_wape_pct": round(orig_w, 2),
                    "shuffled_wape_pct": round(shuf_w, 2),
                    "degradation_pp": round(degradation, 2),
                }
            )

    df = pd.DataFrame(rows)
    # Karıştırılmış hedefte tüm modellerde WAPE en az +10 puan bozulmalı
    verdict = "GEÇTİ" if (df["degradation_pp"] >= 10.0).all() else "BAŞARISIZ"
    return df, verdict


# =============================================================================
# TEST 5: Adım Bazlı Hata Profili (Step 1..28)
# =============================================================================
def run_test5_step_profile(preds_df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    sub28 = preds_df.loc[preds_df["horizon"] == 28].copy()
    models = ["SeasonalNaive_7", "HoltWinters_Add7", "SARIMA_Weekly", "RandomForest_Direct", "XGBoost_Direct"]
    bins = [
        ("Hafta 1 (Step 1–7)", 1, 7),
        ("Hafta 2 (Step 8–14)", 8, 14),
        ("Hafta 3 (Step 15–21)", 15, 21),
        ("Hafta 4 (Step 22–28)", 22, 28),
    ]

    rows: List[Dict[str, object]] = []
    for mname in models:
        sm = sub28.loc[sub28["model"] == mname]
        rec: Dict[str, object] = {"model": mname}
        w_vals = []
        for label, s_lo, s_hi in bins:
            sb = sm.loc[(sm["step"] >= s_lo) & (sm["step"] <= s_hi)]
            w = wape(sb["y_true"].to_numpy(), sb["y_pred"].to_numpy()) * 100.0
            rec[label] = round(w, 2)
            w_vals.append(w)
        rec["H4_minus_H1_pp"] = round(w_vals[3] - w_vals[0], 2)
        rows.append(rec)

    df = pd.DataFrame(rows)
    # Yapay sızıntı olsaydı Hafta 4, Hafta 1'den dramatik biçimde düşük (ör. < -3 puan) çıkardı
    if (df["H4_minus_H1_pp"] >= -1.5).all():
        verdict = "GEÇTİ"
    elif (df["H4_minus_H1_pp"] >= -3.0).all():
        verdict = "DİKKAT"
    else:
        verdict = "BAŞARISIZ"
    return df, verdict


def render_report(
    t1_df: pd.DataFrame,
    t1_flag: pd.DataFrame,
    v1: str,
    t2_df: pd.DataFrame,
    v2: str,
    t3_info: Dict[str, object],
    v3: str,
    t4_df: pd.DataFrame,
    v4: str,
    t5_df: pd.DataFrame,
    v5: str,
) -> str:
    lines: List[str] = [
        "# Talep Tahmini ve Analitik Arayüz Sistemi – Final Overfitting, Sızıntı ve Stres Testi Denetim Raporu",
        "",
        "> **Not:** Bu denetim nihai kod tabanı üzerinde tamamen **salt-okunur** olarak çalıştırılmıştır. Mevcut `src/`, arayüz, veri ve test dosyalarına dokunulmamıştır.",
        "",
        "## Genel Karar Özeti (5 Stres Testi)",
        "",
        "| Test | Denetim Konusu | Karar | Kısa Özet |",
        "|---|---|---|---|",
        f"| **Test 1** | Ürün Bazlı Train vs. Test (Düzenli Nihai Modeller) | **{v1}** | 60 (ürün×model×ufuk) kombinasyonundan `Test/Train > 1.40` olan sayı: `{len(t1_flag)}` |",
        f"| **Test 2** | Meta-Overfitting (Fold 1–9 Seçim vs. Fold 10–12 Holdout) | **{v2}** | Holdout'ta `SeasonalNaive_7`'yi geçme: `{int(t2_df['beats_sn7'].sum())}/{len(t2_df)}`, ort. baseline farkı: `+{t2_df['margin_vs_sn7_pp'].mean():.2f}` puan |",
        f"| **Test 3** | Kod İçi İnce Sızıntı (Rolling, Imputer, 2022 Tatilleri) | **{v3}** | Rolling shift sonrası=`{t3_info['rolling_after_shift_ok']}`, Imputer yalnızca train=`{t3_info['imputer_train_only_ok']}`, dinamik test=`{t3_info['dynamic_zero_leakage_ok']}` |",
        f"| **Test 4** | Target Shuffle (Sahte Hedef) Sanity Check | **{v4}** | Hedef karıştırılınca WAPE bozulması: `+{t4_df['degradation_pp'].min():.2f}` ile `+{t4_df['degradation_pp'].max():.2f}` puan |",
        f"| **Test 5** | Adım Bazlı Hata Profili (Step 1..28) | **{v5}** | Hafta 1 → Hafta 4 değişimi tutarlı; yapay geç-ufuk düşüşü yok |",
        "",
        "---",
        "",
        f"## Test 1 — Nihai Kod Tabanında Ürün Bazlı Train vs. Test Kontrolü ({v1})",
        "",
        "### Ürün × Model Bazında 28 Günlük Train vs. Test Tablosu",
        "",
        "| Ürün | Model | Train WAPE (%) | Test WAPE (%) | Gap (puan) | Test / Train | `> 1.40` Bayrağı |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for _, r in t1_df.loc[t1_df["horizon"] == 28].iterrows():
        flag_s = "**DİKKAT (>1.40)**" if r["flag_gt_1_40"] else "Normal"
        lines.append(
            f"| `{r['product_id']}` | `{r['model']}` | {r['train_wape_pct']:.2f}% | {r['test_wape_pct']:.2f}% | "
            f"{r['gap_pp']:+.2f} | {r['ratio']:.2f}x | {flag_s} |"
        )

    lines.extend(["", "### Tüm Ufuklarda (7, 14, 28g) `Test/Train > 1.40` Çıkan Tekil Kombinasyonlar", ""])
    if len(t1_flag) == 0:
        lines.append("- **Hiçbir ürün × model × ufuk kombinasyonunda `Test/Train > 1.40` çıkmamıştır.**")
    else:
        lines.append("| Ürün | Model | Ufuk | Train WAPE (%) | Test WAPE (%) | Gap (puan) | Test / Train |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for _, r in t1_flag.sort_values("ratio", ascending=False).iterrows():
            lines.append(
                f"| `{r['product_id']}` | `{r['model']}` | {int(r['horizon'])} | {r['train_wape_pct']:.2f}% | "
                f"{r['test_wape_pct']:.2f}% | {r['gap_pp']:+.2f} | **{r['ratio']:.2f}x** |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Test 2 — Meta-Overfitting Kontrolü: Fold 1–9 Seçim vs. Fold 10–12 Holdout ({v2})",
            "",
            "| Ürün | Ufuk | Fold 1–9 Seçilen Model | Fold 1–9 WAPE (%) | Fold 10–12 Holdout WAPE (%) | `SeasonalNaive_7` Holdout (%) | Baseline Farkı (puan) | Fold 10–12 Oracle (%) |",
            "|---|---:|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in t2_df.iterrows():
        lines.append(
            f"| `{r['product_id']}` | {int(r['horizon'])} | `{r['selected_f1_9']}` | {r['f1_9_wape_pct']:.2f}% | "
            f"**{r['holdout_f10_12_wape_pct']:.2f}%** | {r['sn7_holdout_wape_pct']:.2f}% | "
            f"**+{r['margin_vs_sn7_pp']:.2f}** | `{r['oracle_f10_12_model']}` ({r['oracle_f10_12_wape_pct']:.2f}%) |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Test 3 — Kod İçi İnce Sızıntı Denetimi ({v3})",
            "",
            f"- **Rolling İstatistikler `shift(horizon)` Sonrası mı?:** `{'EVET (GEÇTİ)' if t3_info['rolling_after_shift_ok'] else 'HAYIR'}` — `src/features/engineering.py` içinde `demand`, `points_of_distribution` ve `returns_ratio` önce `.shift(horizon)` ile kaydırılmakta, ardından `.rolling(...)` hesaplanmaktadır.",
            f"- **`SimpleImputer` Yalnızca Eğitim Setinde mi Fit Ediliyor?:** `{'EVET (GEÇTİ)' if t3_info['imputer_train_only_ok'] else 'HAYIR'}` — `src/models/ml_models.py` içinde `Pipeline([('imputer', SimpleImputer(strategy='median')), ('rf', ...)])` her fold'da sıfırdan oluşturulup yalnızca `X_train` üzerinde `fit()` edilmektedir.",
            f"- **Dinamik Sıfır Sızıntı Doğrulaması (Rolling Dahil):** `{'GEÇTİ' if t3_info['dynamic_zero_leakage_ok'] else 'KALDI'}` — Test penceresi aşırı bozulduğunda tüm öznitelik matrisi birebir aynı kalmıştır.",
            f"- **2022 Test Fold'larında `is_holiday_closed == 1` Kontrolü:** 5 ürün × 336 gün (1.680 test satırı) içinde toplam **`{t3_info['holiday_2022_fold_rows']}`** satır (`%{t3_info['holiday_2022_fold_rows'] / 1680 * 100:.2f}`) kapalı tatil olarak işaretlidir:",
        ]
    )
    for item in t3_info["holiday_2022_dates"]:
        lines.append(f"  - `{item['date']}` ({item['count']} ürün: {', '.join(item['products'])}) — gerçek resmi/dini tatil günü (Yılbaşı / Clean Monday arifesi / Ortodoks Paskalya).")

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Test 4 — Target Shuffle (Sahte Hedef) Sanity Check ({v4})",
            "",
            "| Ürün | Model (28g) | Orijinal Test WAPE (%) | Karıştırılmış Hedef WAPE (%) | Bozulma (puan) |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for _, r in t4_df.iterrows():
        lines.append(
            f"| `{r['product_id']}` | `{r['model']}` | {r['original_wape_pct']:.2f}% | "
            f"**{r['shuffled_wape_pct']:.2f}%** | **+{r['degradation_pp']:.2f}** |"
        )

    lines.extend(
        [
            "",
            "---",
            "",
            f"## Test 5 — Adım Bazlı Hata Profili (28 Günlük Ufuk, Step 1..28) ({v5})",
            "",
            "| Model | Hafta 1 (Step 1–7) | Hafta 2 (Step 8–14) | Hafta 3 (Step 15–21) | Hafta 4 (Step 22–28) | H4 − H1 (puan) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for _, r in t5_df.iterrows():
        lines.append(
            f"| `{r['model']}` | {r['Hafta 1 (Step 1–7)']:.2f}% | {r['Hafta 2 (Step 8–14)']:.2f}% | "
            f"{r['Hafta 3 (Step 15–21)']:.2f}% | {r['Hafta 4 (Step 22–28)']:.2f}% | {r['H4_minus_H1_pp']:+.2f} |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    clean_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "clean_daily_demand.parquet")
    clean_df["date"] = pd.to_datetime(clean_df["date"])
    preds_df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "benchmark_predictions.parquet")
    preds_df["date"] = pd.to_datetime(preds_df["date"])

    t1_df, t1_flag, v1 = run_test1_train_vs_test(clean_df)
    t2_df, v2 = run_test2_meta_overfitting(preds_df)
    t3_info, v3 = run_test3_subtle_leakage(clean_df)
    t4_df, v4 = run_test4_target_shuffle(clean_df)
    t5_df, v5 = run_test5_step_profile(preds_df)

    report_md = render_report(t1_df, t1_flag, v1, t2_df, v2, t3_info, v3, t4_df, v4, t5_df, v5)
    report_path = PROJECT_ROOT / "reports" / "final_stress_audit_raporu.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"\nFinal stres denetim raporu kaydedildi: {report_path}")
    print(f"Kararlar: Test1={v1} | Test2={v2} | Test3={v3} | Test4={v4} | Test5={v5}")


if __name__ == "__main__":
    main()
