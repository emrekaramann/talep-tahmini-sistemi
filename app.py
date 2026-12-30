"""
Talep Tahmini ve Analitik Arayüz Sistemi — Uzman Analitik Arayüzü (Streamlit)
Tema #4 (Sıcak Minimalist / Soft Light) + 5 Sekme:
  1. Genel Bakış (Dashboard)
  2. Veri Kalitesi ve EDA
  3. Model Karşılaştırması (+ Özellik Önemi)
  4. Backtest İnceleyici
  5. Gelecek Tahmini ve Raporlama
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.ingestion import EXCLUDED_PRODUCTS
from src.features.engineering import build_features_for_product
from src.services.forecast_service import AVAILABLE_MODELS, ForecastService
from src.services.ui_helpers import (
    UNEXPECTED_ERROR_MSG,
    UNEXPECTED_ERROR_SUGGESTION,
    UNEXPECTED_ERROR_TITLE,
    show_user_error_dialog,
)

DOW_LABELS = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
MONTH_LABELS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]

WARM_SERIES_PALETTE = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#F472B6", "#FB7185", "#34D399"]

st.set_page_config(
    page_title="Talep Tahmini ve Analitik Arayüz Sistemi — Uzman",
    page_icon="📊",
    layout="wide",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 10px !important;
            border-color: #374151 !important;
            background-color: #1F2937 !important;
        }
        div[data-testid="stDataFrame"] {
            border-radius: 10px;
            overflow: hidden;
        }
        .reliability-badge {
            display: inline-block;
            padding: 0.28rem 0.75rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.9rem;
            letter-spacing: 0.01em;
        }
        .badge-high { background-color: #064E3B; color: #A7F3D0; }
        .badge-medium { background-color: #78350F; color: #FDE68A; }
        .badge-low { background-color: #7F1D1D; color: #FECACA; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_reliability_badge(label: str, level: str) -> str:
    cls = {"high": "badge-high", "medium": "badge-medium", "low": "badge-low"}.get(level, "badge-medium")
    return f'<span class="reliability-badge {cls}">{label}</span>'


def apply_warm_light_layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(color="#F9FAFB", size=15)),
        paper_bgcolor="#111827",
        plot_bgcolor="#111827",
        font=dict(color="#E5E7EB"),
        xaxis=dict(
            title=dict(text=x_title, font=dict(color="#E5E7EB")),
            gridcolor="#374151",
            linecolor="#4B5563",
            tickfont=dict(color="#D1D5DB"),
        ),
        yaxis=dict(
            title=dict(text=y_title, font=dict(color="#E5E7EB")),
            gridcolor="#374151",
            linecolor="#4B5563",
            tickfont=dict(color="#D1D5DB"),
        ),
        margin=dict(l=40, r=20, t=55, b=40),
        hovermode="x unified",
    )
    return fig


def add_forecast_start_vline(fig: go.Figure, start_date_str: str = "2023-01-01") -> None:
    fig.add_shape(
        type="line",
        x0=start_date_str,
        x1=start_date_str,
        y0=0,
        y1=1,
        xref="x",
        yref="paper",
        line=dict(color="#9CA3AF", width=1.5, dash="dash"),
    )
    fig.add_annotation(
        x=start_date_str,
        y=1.0,
        xref="x",
        yref="paper",
        text="Tahmin Başlangıcı",
        showarrow=False,
        xanchor="left",
        yanchor="top",
        font=dict(size=11, color="#D1D5DB"),
        bgcolor="rgba(17, 24, 39, 0.85)",
    )


@st.cache_resource
def get_service() -> ForecastService:
    return ForecastService(project_root=PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_cached_forecast(
    product_id: str,
    horizon: int,
    model_name: str | None,
    unit_mode: str,
    history_days: int = 60,
):
    return get_service().forecast(
        product_id=product_id,
        horizon=int(horizon),
        model_name=model_name,
        unit_mode=unit_mode,
        history_days=history_days,
    )


@st.cache_data(show_spinner=False)
def compute_feature_importance(product_id: str, horizon: int, ml_model_name: str) -> pd.DataFrame:
    """Seçili ürün, ufuk ve düzenli ML modeli için ilk 10 özellik önemini hesaplar."""
    svc = get_service()
    pdf = svc.clean_df.loc[svc.clean_df["product_id"] == product_id].sort_values("date").copy()
    feat_df, feat_cols = build_features_for_product(pdf, horizon=int(horizon))
    lag_cols = [c for c in feat_cols if c.startswith("demand_lag_") or c.startswith("demand_roll_")]
    train_valid = feat_df.dropna(subset=lag_cols + ["demand_kg"])

    X_train = train_valid[feat_cols]
    y_train = train_valid["demand_kg"].to_numpy(dtype=float)

    if ml_model_name == "XGBoost_Direct":
        model = XGBRegressor(
            n_estimators=150,
            max_depth=3,
            learning_rate=0.03,
            min_child_weight=10,
            reg_lambda=5.0,
            reg_alpha=1.0,
            subsample=0.75,
            colsample_bytree=0.75,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X_train, y_train)
        importances = model.feature_importances_
    else:
        pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "rf",
                    RandomForestRegressor(
                        n_estimators=150,
                        max_depth=5,
                        min_samples_leaf=10,
                        max_features=0.7,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        pipe.fit(X_train, y_train)
        importances = pipe.named_steps["rf"].feature_importances_

    imp_df = (
        pd.DataFrame({"Özellik": feat_cols, "Önem Skoru": importances})
        .sort_values("Önem Skoru", ascending=False)
        .head(10)
        .sort_values("Önem Skoru", ascending=True)
        .reset_index(drop=True)
    )
    return imp_df


def render_overview_tab(svc: ForecastService) -> None:
    st.subheader("Genel Bakış (Dashboard)")
    df = svc.clean_df
    res = svc.results_df

    total_kg = float(df["demand_kg"].sum())
    avg_daily_total = float(df.groupby("date")["demand_kg"].sum().mean())
    best_28 = (
        res.loc[res["horizon"] == 28]
        .sort_values("wape_pooled")
        .groupby("product_id", as_index=False)
        .first()
    )
    avg_best_wape_28 = float(best_28["wape_pooled"].mean()) * 100.0

    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.metric("Aktif Temiz Ürün", f"{len(svc.products)} ürün")
    with c2.container(border=True):
        st.metric("Toplam 3 Yıllık Talep", f"{total_kg:,.0f} kg")
    with c3.container(border=True):
        st.metric("Günlük Ortalama Toplam Talep", f"{avg_daily_total:,.1f} kg")
    with c4.container(border=True):
        st.metric("28 Gün En İyi Model Ort. WAPE", f"%{avg_best_wape_28:.2f}")

    st.markdown("#### 5 Ürünün Özet KPI Tablosu (2020–2022)")
    kpi_rows = []
    for pid, grp in df.groupby("product_id"):
        kpi_rows.append(
            {
                "Ürün": pid,
                "Gün Sayısı": int(len(grp)),
                "Toplam Talep (kg)": round(float(grp["demand_kg"].sum()), 1),
                "Günlük Ortalama (kg)": round(float(grp["demand_kg"].mean()), 2),
                "Medyan (kg)": round(float(grp["demand_kg"].median()), 2),
                "Maks. Günlük (kg)": round(float(grp["demand_kg"].max()), 2),
                "Kapalı Tatil Günü": int(grp["is_holiday_closed"].sum()),
                "Kırpılan Negatif Gün": int(grp["was_negative_net_sales"].sum()),
                "Birim Ağırlık (kg)": float(grp["unit_weight_kg"].iloc[0]),
            }
        )
    st.dataframe(pd.DataFrame(kpi_rows), use_container_width=True, hide_index=True)

    with st.container(border=True):
        monthly = (
            df.assign(year_month=df["date"].dt.to_period("M").dt.to_timestamp())
            .groupby(["year_month", "product_id"], as_index=False)["demand_kg"]
            .sum()
        )
        fig = px.line(
            monthly,
            x="year_month",
            y="demand_kg",
            color="product_id",
            color_discrete_sequence=WARM_SERIES_PALETTE,
            labels={"year_month": "Tarih", "demand_kg": "Aylık Toplam Talep (kg)", "product_id": "Ürün"},
        )
        apply_warm_light_layout(fig, "Ürün Bazlı Aylık Talep Trendi (2020–2022)", "Tarih", "Aylık Toplam Talep (kg)")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Ürün × Ufuk Bazında En İyi Modeller (Pooled WAPE)")
    best_rows = []
    for pid in svc.products:
        for h in svc.horizons:
            b = svc.get_best_model_row(pid, h)
            best_rows.append(
                {
                    "Ürün": pid,
                    "Ufuk (Gün)": h,
                    "En İyi Model": b["model"],
                    "Pooled WAPE (%)": round(float(b["wape_pooled"]) * 100.0, 2),
                    "Fold Ort. WAPE (%)": round(float(b["wape_fold_mean"]) * 100.0, 2),
                    "Pooled MASE": round(float(b["mase_pooled"]), 3),
                    "Fold Ort. MASE": round(float(b["mase_fold_mean"]), 3),
                }
            )
    st.dataframe(pd.DataFrame(best_rows), use_container_width=True, hide_index=True)


def render_eda_tab(svc: ForecastService) -> None:
    st.subheader("Veri Kalitesi ve Keşifçi Veri Analizi (EDA)")
    df = svc.clean_df

    st.markdown("#### Kapsam Dışı Bırakılan Ürünler ve Gerekçeleri (Aşama 2–3 Doğrulama)")
    excl_df = pd.DataFrame(
        [{"Ürün": k, "Durum": "Hariç Tutuldu", "Gerekçe": v} for k, v in EXCLUDED_PRODUCTS.items()]
    )
    st.dataframe(excl_df, use_container_width=True, hide_index=True)

    st.info(
        "Uygulanan temizleme kuralları: product_1 ve product_2 (2020) sütun kaymaları düzeltildi; "
        "product_2 (2022) sütun adı eşitlendi; product_5 (2022) 367. özet satırı çıkarılıp 87 eksik Year değeri 2022 ile dolduruldu; "
        "tüm 'Infinity'/'∞' metinleri NaN'a çevrildi; her ürün 1.096 günlük kesintisiz takvim ızgarasına oturtuldu."
    )

    col_left, col_right = st.columns(2)
    with col_left.container(border=True):
        dow_df = (
            df.assign(dow=df["date"].dt.dayofweek)
            .groupby(["product_id", "dow"], as_index=False)["demand_kg"]
            .mean()
        )
        dow_df["Gün"] = dow_df["dow"].map(lambda i: DOW_LABELS[int(i)])
        fig_dow = px.line(
            dow_df,
            x="Gün",
            y="demand_kg",
            color="product_id",
            markers=True,
            color_discrete_sequence=WARM_SERIES_PALETTE,
            category_orders={"Gün": DOW_LABELS},
            labels={"demand_kg": "Ortalama Günlük Talep (kg)", "product_id": "Ürün"},
        )
        apply_warm_light_layout(fig_dow, "Haftanın Günü Mevsimselliği", "Gün", "Ortalama Günlük Talep (kg)")
        st.plotly_chart(fig_dow, use_container_width=True)

    with col_right.container(border=True):
        m_df = (
            df.assign(month=df["date"].dt.month)
            .groupby(["product_id", "month"], as_index=False)["demand_kg"]
            .mean()
        )
        m_df["Ay"] = m_df["month"].map(lambda m: MONTH_LABELS[int(m) - 1])
        fig_m = px.line(
            m_df,
            x="Ay",
            y="demand_kg",
            color="product_id",
            markers=True,
            color_discrete_sequence=WARM_SERIES_PALETTE,
            category_orders={"Ay": MONTH_LABELS},
            labels={"demand_kg": "Ortalama Günlük Talep (kg)", "product_id": "Ürün"},
        )
        apply_warm_light_layout(fig_m, "Aylık Mevsimsellik Profili (2020–2022 Ort.)", "Ay", "Ortalama Günlük Talep (kg)")
        st.plotly_chart(fig_m, use_container_width=True)

    st.info(
        "**Resmî Veri Kaynağı:** Dairy Supply Chain Sales Dataset (MEVGAL, 2020–2022), "
        "Zenodo: https://zenodo.org/records/7853252  \n"
        "**İlgili Makale:** I. Siniosoglou et al., *\"Evaluating the Effect of Volatile Federated Timeseries on Modern DNNs: "
        "Attention over Long/Short Memory,\"* IEEE MOCAST 2023."
    )


def render_model_comparison_tab(svc: ForecastService) -> None:
    st.subheader("Model Karşılaştırması (12-Fold Expanding Window Walk-Forward)")
    res = svc.results_df.copy()

    c1, c2 = st.columns(2)
    sel_horizon = c1.selectbox("Tahmin Ufku (Gün)", options=svc.horizons, index=2, key="mc_horizon")
    sel_products = c2.multiselect(
        "Ürün Filtresi", options=svc.products, default=svc.products, key="mc_products"
    )

    sub = res.loc[(res["horizon"] == sel_horizon) & (res["product_id"].isin(sel_products))].copy()
    sub["Pooled WAPE (%)"] = (sub["wape_pooled"] * 100.0).round(2)
    sub["Fold Ort. WAPE (%)"] = (sub["wape_fold_mean"] * 100.0).round(2)

    with st.container(border=True):
        fig_bar = px.bar(
            sub,
            x="product_id",
            y="Pooled WAPE (%)",
            color="model",
            barmode="group",
            color_discrete_sequence=WARM_SERIES_PALETTE,
            labels={"product_id": "Ürün", "model": "Model"},
        )
        apply_warm_light_layout(
            fig_bar,
            f"Ufuk = {sel_horizon} Gün — Ürün Bazında Pooled WAPE (%) Karşılaştırması",
            "Ürün",
            "Pooled WAPE (%) — Düşük Daha İyi",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("#### Detaylı Metrik Tablosu")
    disp_cols = [
        "product_id",
        "model",
        "horizon",
        "Pooled WAPE (%)",
        "Fold Ort. WAPE (%)",
        "mase_pooled",
        "mase_fold_mean",
        "mae_pooled",
        "rmse_pooled",
        "avg_fit_predict_sec",
    ]
    rename_map = {
        "product_id": "Ürün",
        "model": "Model",
        "horizon": "Ufuk",
        "mase_pooled": "Pooled MASE",
        "mase_fold_mean": "Fold Ort. MASE",
        "mae_pooled": "Pooled MAE (kg)",
        "rmse_pooled": "Pooled RMSE (kg)",
        "avg_fit_predict_sec": "Ort. Süre (sn/fold)",
    }
    st.dataframe(
        sub[disp_cols].rename(columns=rename_map).sort_values(["Ürün", "Pooled WAPE (%)"]),
        use_container_width=True,
        hide_index=True,
    )

    # Bonus Grafik: Özellik Önemi (Feature Importance)
    st.markdown("#### Makine Öğrenmesi Açıklanabilirliği — Özellik Önemi (İlk 10 Özellik)")
    fi_c1, fi_c2 = st.columns(2)
    fi_pid = fi_c1.selectbox("Özellik Önemi İçin Ürün", options=svc.products, key="fi_pid")
    fi_model = fi_c2.radio(
        "ML Modeli",
        options=["XGBoost_Direct", "RandomForest_Direct"],
        horizontal=True,
        key="fi_model",
    )
    with st.container(border=True):
        with st.spinner("Özellik önemleri hesaplanıyor..."):
            imp_df = compute_feature_importance(fi_pid, int(sel_horizon), fi_model)
        fig_fi = px.bar(
            imp_df,
            x="Önem Skoru",
            y="Özellik",
            orientation="h",
            color_discrete_sequence=["#10B981"],
        )
        apply_warm_light_layout(
            fig_fi,
            f"{fi_pid} ({sel_horizon} Gün) — {fi_model} En Etkili 10 Özellik",
            "Özellik Önem Skoru",
            "Öznitelik",
        )
        fig_fi.update_layout(hovermode="y unified")
        st.plotly_chart(fig_fi, use_container_width=True)

    st.info(
        "**Ezberleme (Overfitting) ve Genelleme Denetimi Özeti:** 12-fold Train vs. Test denetiminde "
        "istatistiksel modellerde ezberleme olmadığı (**1,06x–1,10x** Test/Train oranı) doğrulanmıştır. "
        "Ağaç tabanlı ML modelleri (`RandomForest_Direct`, `XGBoost_Direct`) düzenlileştirme (regularization) "
        "ile **1,23x–1,30x** bandına çekilerek hem aşırı uyum engellenmiş hem de test genelleme performansı iyileştirilmiştir."
    )
    train_test_fig = PROJECT_ROOT / "reports" / "figures" / "train_vs_test_wape.png"
    with st.expander("Train vs. Test Genelleme Grafiğini Göster (12-Fold Denetim)"):
        if train_test_fig.exists():
            st.image(
                str(train_test_fig),
                caption="Train (In-Sample) vs. Test (12-Fold Walk-Forward) WAPE Karşılaştırması ve Regularization Etkisi",
                use_container_width=True,
            )
        else:
            st.warning("Genelleme grafiği bulunamadı.")


def render_backtest_tab(svc: ForecastService) -> None:
    st.subheader("Backtest İnceleyici (12-Fold Walk-Forward)")
    preds = svc.preds_df

    c1, c2, c3, c4 = st.columns([1.2, 1, 1, 2.2])
    pid = c1.selectbox("Ürün", options=svc.products, key="bt_pid")
    horizon = c2.selectbox("Ufuk (Gün)", options=svc.horizons, index=2, key="bt_h")
    fold_ids = sorted(int(f) for f in preds["fold_id"].unique().tolist())
    fold_id = c3.selectbox("Fold (2022)", options=fold_ids, index=min(6, len(fold_ids) - 1), key="bt_fold")

    best_model = str(svc.get_best_model_row(pid, horizon)["model"])
    default_models = list(dict.fromkeys([best_model, "HoltWinters_Add7", "SeasonalNaive_7"]))
    sel_models = c4.multiselect(
        "Karşılaştırılacak Modeller", options=list(AVAILABLE_MODELS), default=default_models, key="bt_models"
    )

    if not sel_models:
        st.warning("En az bir model seçiniz.")
        return

    sub = preds.loc[
        (preds["product_id"] == pid)
        & (preds["horizon"] == horizon)
        & (preds["fold_id"] == fold_id)
        & (preds["model"].isin(sel_models))
    ].sort_values("date")

    actual = sub.loc[sub["model"] == sel_models[0]].sort_values("date")
    with st.container(border=True):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=actual["date"],
                y=actual["y_true"],
                mode="lines+markers",
                name="Gerçek Talep (kg)",
                line=dict(color="#FFFFFF", width=2.6),
            )
        )
        for idx, mname in enumerate(sel_models):
            mp = sub.loc[sub["model"] == mname].sort_values("date")
            fig.add_trace(
                go.Scatter(
                    x=mp["date"],
                    y=mp["y_pred"],
                    mode="lines+markers",
                    name=mname,
                    line=dict(color=WARM_SERIES_PALETTE[idx % len(WARM_SERIES_PALETTE)], width=2.0),
                )
            )
        apply_warm_light_layout(
            fig,
            f"{pid} — Fold {fold_id} ({actual['date'].min().strftime('%Y-%m-%d')} .. {actual['date'].max().strftime('%Y-%m-%d')})",
            "Tarih",
            "Talep (kg)",
        )
        st.plotly_chart(fig, use_container_width=True)

    err_rows = []
    for mname in sel_models:
        mp = sub.loc[sub["model"] == mname]
        yt = mp["y_true"].to_numpy(dtype=float)
        yp = mp["y_pred"].to_numpy(dtype=float)
        fold_mae = float(np.mean(np.abs(yt - yp)))
        fold_rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
        denom = float(np.sum(np.abs(yt)))
        fold_wape = (float(np.sum(np.abs(yt - yp))) / denom * 100.0) if denom > 0 else np.nan
        err_rows.append(
            {
                "Model": mname,
                "Fold MAE (kg)": round(fold_mae, 2),
                "Fold RMSE (kg)": round(fold_rmse, 2),
                "Fold WAPE (%)": round(fold_wape, 2),
            }
        )
    st.dataframe(pd.DataFrame(err_rows).sort_values("Fold WAPE (%)"), use_container_width=True, hide_index=True)


def render_forecast_tab(svc: ForecastService) -> None:
    st.subheader("Gelecek Tahmini ve Raporlama (2023-01-01 Başlangıçlı)")

    c1, c2, c3, c4 = st.columns(4)
    pid = c1.selectbox("Ürün", options=svc.products, key="fc_pid")
    horizon = c2.selectbox("Tahmin Ufku (Gün)", options=svc.horizons, index=2, key="fc_h")
    unit_choice = c3.radio("Gösterim Birimi", options=["Kilogram (kg)", "Tahmini Adet"], horizontal=True, key="fc_unit")
    model_choice = c4.selectbox(
        "Model Seçimi",
        options=["Otomatik En İyi"] + list(AVAILABLE_MODELS),
        key="fc_model",
    )

    unit_mode = "kg" if unit_choice.startswith("Kilogram") else "unit"
    manual_model = None if model_choice == "Otomatik En İyi" else model_choice

    try:
        with st.spinner("Model eğitiliyor ve ileriye dönük tahmin üretiliyor..."):
            res = get_cached_forecast(
                product_id=pid,
                horizon=int(horizon),
                model_name=manual_model,
                unit_mode=unit_mode,
            )
    except ValueError as exc:
        show_user_error_dialog("Geçersiz Tahmin Seçimi", str(exc), UNEXPECTED_ERROR_SUGGESTION, severity="warning")
        return
    except Exception:
        show_user_error_dialog(UNEXPECTED_ERROR_TITLE, UNEXPECTED_ERROR_MSG, UNEXPECTED_ERROR_SUGGESTION)
        return

    if res.unit_note:
        st.info(res.unit_note)

    k1, k2, k3, k4 = st.columns(4)
    with k1.container(border=True):
        st.metric("Kullanılan Model", res.model_name)
        st.caption("Otomatik En İyi" if res.selection_mode == "auto" else "Manuel Seçim")
    with k2.container(border=True):
        st.metric(f"Beklenen Toplam ({res.unit_label})", f"{res.total_expected:,.2f}")
        st.caption(f"Önceki {horizon} güne göre: {res.pct_change_vs_prev:+.1f}%")
    with k3.container(border=True):
        st.metric("En Yoğun Gün", f"{res.peak_date.strftime('%Y-%m-%d')}")
        st.caption(f"{res.peak_day_name} • {res.peak_value:,.2f} {res.unit_label}")
    with k4.container(border=True):
        wape_pct = res.reliability.wape_pooled * 100.0
        past_accuracy = max(0.0, 100.0 - wape_pct)
        st.metric("Geçmiş Doğruluk", f"%{past_accuracy:.1f}")
        st.caption(f"WAPE %{wape_pct:.2f} • Fold MASE {res.reliability.mase_fold_mean:.3f}")

    with st.container(border=True):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=res.history_df["date"],
                y=res.history_df["demand_display"],
                mode="lines",
                name="Son 60 Gün Gerçekleşen",
                line=dict(color="#FFFFFF", width=2.2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=res.forecast_df["date"],
                y=res.forecast_df["high"],
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=res.forecast_df["date"],
                y=res.forecast_df["conservative"],
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.22)",
                line=dict(width=0),
                name="Temkinli – Yüksek Senaryo Bandı",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=res.forecast_df["date"],
                y=res.forecast_df["expected"],
                mode="lines+markers",
                name="Beklenen Tahmin",
                line=dict(color="#10B981", width=2.6),
            )
        )
        add_forecast_start_vline(fig, res.forecast_df["date"].iloc[0].strftime("%Y-%m-%d"))
        apply_warm_light_layout(
            fig,
            f"{pid} — {horizon} Günlük Talep Tahmini ({res.model_name}, {res.unit_label})",
            "Tarih",
            f"Talep ({res.unit_label})",
        )
        st.plotly_chart(fig, use_container_width=True)

    disp_df = res.forecast_df.copy()
    disp_df["date"] = disp_df["date"].dt.strftime("%Y-%m-%d")
    disp_df = disp_df.rename(
        columns={
            "date": "Tarih",
            "day_name": "Gün",
            "conservative": f"Temkinli ({res.unit_label})",
            "expected": f"Beklenen ({res.unit_label})",
            "high": f"Yüksek Talep ({res.unit_label})",
        }
    )
    st.dataframe(disp_df, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    csv_bytes = disp_df.to_csv(index=False).encode("utf-8")
    md_text = svc.render_markdown_summary(res, include_technical=True)
    d1.download_button(
        label="CSV Tablosunu İndir",
        data=csv_bytes,
        file_name=f"tahmin_{pid}_{horizon}g_{res.model_name}.csv",
        mime="text/csv",
    )
    d2.download_button(
        label="Markdown Raporunu İndir",
        data=md_text.encode("utf-8"),
        file_name=f"rapor_{pid}_{horizon}g_{res.model_name}.md",
        mime="text/markdown",
    )


def main() -> None:
    inject_custom_css()
    st.title("Talep Tahmini ve Analitik Arayüz Sistemi")
    st.caption("Uzman Analitik Arayüzü • 5 Temiz Ürün (2020–2022) • 12-Fold Walk-Forward Doğrulama")

    svc = get_service()
    tabs = st.tabs(
        [
            "1. Genel Bakış",
            "2. Veri Kalitesi ve EDA",
            "3. Model Karşılaştırması",
            "4. Backtest İnceleyici",
            "5. Gelecek Tahmini ve Raporlama",
        ]
    )
    with tabs[0]:
        render_overview_tab(svc)
    with tabs[1]:
        render_eda_tab(svc)
    with tabs[2]:
        render_model_comparison_tab(svc)
    with tabs[3]:
        render_backtest_tab(svc)
    with tabs[4]:
        render_forecast_tab(svc)


if __name__ == "__main__":
    main()
