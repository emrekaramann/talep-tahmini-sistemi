"""
Talep Tahmini ve Analitik Arayüz Sistemi — Tek Linkte Çift Modlu Ana Giriş (Streamlit Cloud)

Sol menüdeki mod seçici ile iki deneyim arasında geçiş yapılabilir:
  - Son Kullanıcı Modu (varsayılan): Teknik jargonsuz karar destek ve planlama ekranı
  - Uzman Analitik Modu: 5 sekmeli teknik analiz, model karşılaştırma, backtest ve raporlama ekranı
"""

from __future__ import annotations

import sys
from pathlib import Path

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
from src.services.custom_csv_service import (
    MIN_SARIMA_DAYS,
    forecast_custom_series,
    generate_sample_csv,
    get_available_models_for_length,
    guess_default_columns,
    prepare_daily_series,
    read_csv_safely,
)
from src.services.forecast_service import AVAILABLE_MODELS, ForecastService
from src.services.ui_helpers import (
    UNEXPECTED_ERROR_MSG,
    UNEXPECTED_ERROR_SUGGESTION,
    UNEXPECTED_ERROR_TITLE,
    show_user_error_dialog,
)

DOW_LABELS = ["Pzt", "Sal", "Çar", "Per", "Cum", "Cmt", "Paz"]
MONTH_LABELS = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"]
DARK_SERIES_PALETTE = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA", "#F472B6", "#FB7185", "#34D399"]

PRODUCT_LABELS = {
    "product_1": "Ürün 1 (product_1)",
    "product_2": "Ürün 2 (product_2)",
    "product_3": "Ürün 3 (product_3)",
    "product_5": "Ürün 5 (product_5)",
    "product_7": "Ürün 7 (product_7)",
}

st.set_page_config(
    page_title="Talep Tahmini ve Analitik Arayüz Sistemi",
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
            padding: 0.28rem 0.78rem;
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


def apply_dark_layout(fig: go.Figure, title: str, x_title: str, y_title: str) -> go.Figure:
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

    return (
        pd.DataFrame({"Özellik": feat_cols, "Önem Skoru": importances})
        .sort_values("Önem Skoru", ascending=False)
        .head(10)
        .sort_values("Önem Skoru", ascending=True)
        .reset_index(drop=True)
    )


# =============================================================================
# SON KULLANICI MODU (TEKNİK JARGONSUZ KARAR DESTEK)
# =============================================================================
def render_end_user_mode(svc: ForecastService) -> None:
    st.title("Talep Tahmini ve Analitik Arayüz Sistemi")
    st.caption("Sipariş ve stok planlaması için sadeleştirilmiş talep öngörü ekranı")

    with st.sidebar:
        st.divider()
        st.header("Planlama Seçimleri")
        selected_product = st.selectbox(
            "Ürün Seçin",
            options=svc.products,
            format_func=lambda p: PRODUCT_LABELS.get(p, p),
            key="eu_product",
        )
        selected_horizon = st.radio(
            "Tahmin Süresi",
            options=[7, 14, 28],
            index=2,
            format_func=lambda d: f"{d} Gün",
            horizontal=True,
            key="eu_horizon",
        )
        selected_unit_label = st.radio(
            "Gösterim Birimi",
            options=["Kilogram (kg)", "Tahmini Adet"],
            index=0,
            key="eu_unit",
        )
        unit_mode = "kg" if selected_unit_label.startswith("Kilogram") else "unit"

    try:
        with st.spinner("Talep öngörüsü hazırlanıyor..."):
            res = get_cached_forecast(
                product_id=selected_product,
                horizon=int(selected_horizon),
                model_name=None,
                unit_mode=unit_mode,
                history_days=60,
            )
    except ValueError as exc:
        show_user_error_dialog("Geçersiz Seçim", str(exc), UNEXPECTED_ERROR_SUGGESTION, severity="warning")
        return
    except Exception:
        show_user_error_dialog(UNEXPECTED_ERROR_TITLE, UNEXPECTED_ERROR_MSG, UNEXPECTED_ERROR_SUGGESTION)
        return

    if res.unit_note:
        st.info(res.unit_note)

    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.metric(
            f"Beklenen Toplam Talep ({res.horizon} Gün)",
            f"{res.total_expected:,.0f} {res.unit_label}",
        )
        st.caption(f"Senaryo aralığı: {res.total_conservative:,.0f} – {res.total_high:,.0f} {res.unit_label}")
    with c2.container(border=True):
        st.metric("En Yoğun Beklenen Gün", f"{res.peak_date.strftime('%d.%m.%Y')}")
        st.caption(f"{res.peak_day_name} • {res.peak_value:,.0f} {res.unit_label}")
    with c3.container(border=True):
        st.metric(f"Önceki {res.horizon} Güne Göre Değişim", f"{res.pct_change_vs_prev:+.1f}%")
        st.caption(f"Önceki dönem: {res.prev_period_total:,.0f} {res.unit_label}")
    with c4.container(border=True):
        wape_pct = res.reliability.wape_pooled * 100.0
        past_accuracy = max(0.0, 100.0 - wape_pct)
        st.metric("Geçmiş Doğruluk", f"%{past_accuracy:.1f}")
        st.caption("12 dönemlik geçmiş test ortalaması")

    with st.container(border=True):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=res.history_df["date"],
                y=res.history_df["demand_display"],
                mode="lines",
                name="Son 60 Gün Gerçekleşen Satış",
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
                name="Temkinli – Yüksek Talep Bandı",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=res.forecast_df["date"],
                y=res.forecast_df["expected"],
                mode="lines+markers",
                name="Beklenen Talep Tahmini",
                line=dict(color="#10B981", width=2.8),
            )
        )
        add_forecast_start_vline(fig, res.forecast_df["date"].iloc[0].strftime("%Y-%m-%d"))
        apply_dark_layout(
            fig,
            f"{PRODUCT_LABELS.get(selected_product, selected_product)} — Son 60 Gün ve Önümüzdeki {res.horizon} Günlük Talep Öngörüsü",
            "Tarih",
            f"Günlük Talep ({res.unit_label})",
        )
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Günlük Tahmin ve Senaryo Tablosu")
    table_df = res.forecast_df.copy()
    table_df["Tarih"] = table_df["date"].dt.strftime("%Y-%m-%d")
    table_df = table_df[["Tarih", "day_name", "conservative", "expected", "high"]].rename(
        columns={
            "day_name": "Gün Adı",
            "conservative": f"Temkinli ({res.unit_label})",
            "expected": f"Beklenen ({res.unit_label})",
            "high": f"Yüksek Talep ({res.unit_label})",
        }
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    d1.download_button(
        label="Günlük Tahmin Tablosunu İndir (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name=f"talep_tahmini_{selected_product}_{res.horizon}gun.csv",
        mime="text/csv",
    )
    d2.download_button(
        label="Özet Planlama Raporunu İndir (Markdown)",
        data=svc.render_markdown_summary(res, include_technical=False).encode("utf-8"),
        file_name=f"talep_ozeti_{selected_product}_{res.horizon}gun.md",
        mime="text/markdown",
    )


# =============================================================================
# UZMAN ANALİTİK MODU (5 SEKME)
# =============================================================================
def render_expert_mode(svc: ForecastService) -> None:
    st.title("Talep Tahmini ve Analitik Arayüz Sistemi")
    st.caption("Uzman Analitik Modu • 5 Temiz Ürün (2020–2022) • 12-Fold Walk-Forward Doğrulama")

    tabs = st.tabs(
        [
            "1. Genel Bakış",
            "2. Veri Kalitesi ve EDA",
            "3. Model Karşılaştırması",
            "4. Backtest İnceleyici",
            "5. Gelecek Tahmini ve Raporlama",
        ]
    )

    df = svc.clean_df
    res_df = svc.results_df

    # Sekme 1: Genel Bakış
    with tabs[0]:
        st.subheader("Genel Bakış (Dashboard)")
        total_kg = float(df["demand_kg"].sum())
        avg_daily_total = float(df.groupby("date")["demand_kg"].sum().mean())
        best_28 = (
            res_df.loc[res_df["horizon"] == 28]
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

        kpi_rows = [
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
            for pid, grp in df.groupby("product_id")
        ]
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
                color_discrete_sequence=DARK_SERIES_PALETTE,
                labels={"year_month": "Tarih", "demand_kg": "Aylık Toplam Talep (kg)", "product_id": "Ürün"},
            )
            apply_dark_layout(fig, "Ürün Bazlı Aylık Talep Trendi (2020–2022)", "Tarih", "Aylık Toplam Talep (kg)")
            st.plotly_chart(fig, use_container_width=True)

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

    # Sekme 2: Veri Kalitesi ve EDA
    with tabs[1]:
        st.subheader("Veri Kalitesi ve Keşifçi Veri Analizi (EDA)")
        excl_df = pd.DataFrame(
            [{"Ürün": k, "Durum": "Hariç Tutuldu", "Gerekçe": v} for k, v in EXCLUDED_PRODUCTS.items()]
        )
        st.dataframe(excl_df, use_container_width=True, hide_index=True)

        col_l, col_r = st.columns(2)
        with col_l.container(border=True):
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
                color_discrete_sequence=DARK_SERIES_PALETTE,
                category_orders={"Gün": DOW_LABELS},
                labels={"demand_kg": "Ortalama Günlük Talep (kg)", "product_id": "Ürün"},
            )
            apply_dark_layout(fig_dow, "Haftanın Günü Mevsimselliği", "Gün", "Ortalama Günlük Talep (kg)")
            st.plotly_chart(fig_dow, use_container_width=True)

        with col_r.container(border=True):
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
                color_discrete_sequence=DARK_SERIES_PALETTE,
                category_orders={"Ay": MONTH_LABELS},
                labels={"demand_kg": "Ortalama Günlük Talep (kg)", "product_id": "Ürün"},
            )
            apply_dark_layout(fig_m, "Aylık Mevsimsellik Profili (2020–2022 Ort.)", "Ay", "Ortalama Günlük Talep (kg)")
            st.plotly_chart(fig_m, use_container_width=True)

        st.info(
            "**Resmî Veri Kaynağı:** Dairy Supply Chain Sales Dataset (MEVGAL, 2020–2022), "
            "Zenodo: https://zenodo.org/records/7853252  \n"
            "**İlgili Makale:** I. Siniosoglou et al., *\"Evaluating the Effect of Volatile Federated Timeseries on Modern DNNs: "
            "Attention over Long/Short Memory,\"* IEEE MOCAST 2023."
        )

    # Sekme 3: Model Karşılaştırması + Özellik Önemi + Genelleme Denetimi Özeti
    with tabs[2]:
        st.subheader("Model Karşılaştırması (12-Fold Expanding Window Walk-Forward)")
        c1, c2 = st.columns(2)
        sel_horizon = c1.selectbox("Tahmin Ufku (Gün)", options=svc.horizons, index=2, key="ex_mc_h")
        sel_products = c2.multiselect("Ürün Filtresi", options=svc.products, default=svc.products, key="ex_mc_p")

        sub = res_df.loc[(res_df["horizon"] == sel_horizon) & (res_df["product_id"].isin(sel_products))].copy()
        sub["Pooled WAPE (%)"] = (sub["wape_pooled"] * 100.0).round(2)
        sub["Fold Ort. WAPE (%)"] = (sub["wape_fold_mean"] * 100.0).round(2)

        with st.container(border=True):
            fig_bar = px.bar(
                sub,
                x="product_id",
                y="Pooled WAPE (%)",
                color="model",
                barmode="group",
                color_discrete_sequence=DARK_SERIES_PALETTE,
                labels={"product_id": "Ürün", "model": "Model"},
            )
            apply_dark_layout(
                fig_bar,
                f"Ufuk = {sel_horizon} Gün — Ürün Bazında Pooled WAPE (%) Karşılaştırması",
                "Ürün",
                "Pooled WAPE (%) — Düşük Daha İyi",
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        disp_cols = [
            "product_id", "model", "horizon", "Pooled WAPE (%)", "Fold Ort. WAPE (%)",
            "mase_pooled", "mase_fold_mean", "mae_pooled", "rmse_pooled", "avg_fit_predict_sec",
        ]
        st.dataframe(
            sub[disp_cols]
            .rename(
                columns={
                    "product_id": "Ürün",
                    "model": "Model",
                    "horizon": "Ufuk",
                    "mase_pooled": "Pooled MASE",
                    "mase_fold_mean": "Fold Ort. MASE",
                    "mae_pooled": "Pooled MAE (kg)",
                    "rmse_pooled": "Pooled RMSE (kg)",
                    "avg_fit_predict_sec": "Ort. Süre (sn/fold)",
                }
            )
            .sort_values(["Ürün", "Pooled WAPE (%)"]),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Makine Öğrenmesi Açıklanabilirliği — Özellik Önemi (İlk 10 Özellik)")
        fi_c1, fi_c2 = st.columns(2)
        fi_pid = fi_c1.selectbox("Ürün", options=svc.products, key="ex_fi_p")
        fi_model = fi_c2.radio("ML Modeli", options=["XGBoost_Direct", "RandomForest_Direct"], horizontal=True, key="ex_fi_m")
        with st.container(border=True):
            imp_df = compute_feature_importance(fi_pid, int(sel_horizon), fi_model)
            fig_fi = px.bar(imp_df, x="Önem Skoru", y="Özellik", orientation="h", color_discrete_sequence=["#10B981"])
            apply_dark_layout(fig_fi, f"{fi_pid} ({sel_horizon} Gün) — {fi_model} En Etkili 10 Özellik", "Özellik Önem Skoru", "Öznitelik")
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

    # Sekme 4: Backtest İnceleyici
    with tabs[3]:
        st.subheader("Backtest İnceleyici (12-Fold Walk-Forward)")
        preds = svc.preds_df
        c1, c2, c3, c4 = st.columns([1.2, 1, 1, 2.2])
        pid = c1.selectbox("Ürün", options=svc.products, key="ex_bt_p")
        horizon = c2.selectbox("Ufuk (Gün)", options=svc.horizons, index=2, key="ex_bt_h")
        fold_ids = sorted(int(f) for f in preds["fold_id"].unique().tolist())
        fold_id = c3.selectbox("Fold (2022)", options=fold_ids, index=min(6, len(fold_ids) - 1), key="ex_bt_f")
        best_model = str(svc.get_best_model_row(pid, horizon)["model"])
        sel_models = c4.multiselect(
            "Karşılaştırılacak Modeller",
            options=list(AVAILABLE_MODELS),
            default=list(dict.fromkeys([best_model, "HoltWinters_Add7", "SeasonalNaive_7"])),
            key="ex_bt_m",
        )
        if sel_models:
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
                        x=actual["date"], y=actual["y_true"], mode="lines+markers",
                        name="Gerçek Talep (kg)", line=dict(color="#FFFFFF", width=2.6),
                    )
                )
                for idx, mname in enumerate(sel_models):
                    mp = sub.loc[sub["model"] == mname].sort_values("date")
                    fig.add_trace(
                        go.Scatter(
                            x=mp["date"], y=mp["y_pred"], mode="lines+markers",
                            name=mname, line=dict(color=DARK_SERIES_PALETTE[idx % len(DARK_SERIES_PALETTE)], width=2.0),
                        )
                    )
                apply_dark_layout(
                    fig,
                    f"{pid} — Fold {fold_id} ({actual['date'].min().strftime('%Y-%m-%d')} .. {actual['date'].max().strftime('%Y-%m-%d')})",
                    "Tarih",
                    "Talep (kg)",
                )
                st.plotly_chart(fig, use_container_width=True)

    # Sekme 5: Gelecek Tahmini ve Raporlama
    with tabs[4]:
        st.subheader("Gelecek Tahmini ve Raporlama (2023-01-01 Başlangıçlı)")
        c1, c2, c3, c4 = st.columns(4)
        pid = c1.selectbox("Ürün", options=svc.products, key="ex_fc_p")
        horizon = c2.selectbox("Tahmin Ufku (Gün)", options=svc.horizons, index=2, key="ex_fc_h")
        unit_choice = c3.radio("Gösterim Birimi", options=["Kilogram (kg)", "Tahmini Adet"], horizontal=True, key="ex_fc_u")
        model_choice = c4.selectbox("Model Seçimi", options=["Otomatik En İyi"] + list(AVAILABLE_MODELS), key="ex_fc_m")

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
                    x=res.history_df["date"], y=res.history_df["demand_display"],
                    mode="lines", name="Son 60 Gün Gerçekleşen", line=dict(color="#FFFFFF", width=2.2),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=res.forecast_df["date"], y=res.forecast_df["high"],
                    mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=res.forecast_df["date"], y=res.forecast_df["conservative"],
                    mode="lines", fill="tonexty", fillcolor="rgba(16, 185, 129, 0.22)",
                    line=dict(width=0), name="Temkinli – Yüksek Senaryo Bandı",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=res.forecast_df["date"], y=res.forecast_df["expected"],
                    mode="lines+markers", name="Beklenen Tahmin", line=dict(color="#10B981", width=2.6),
                )
            )
            add_forecast_start_vline(fig, res.forecast_df["date"].iloc[0].strftime("%Y-%m-%d"))
            apply_dark_layout(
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
        d1.download_button(
            label="CSV Tablosunu İndir",
            data=disp_df.to_csv(index=False).encode("utf-8"),
            file_name=f"tahmin_{pid}_{horizon}g_{res.model_name}.csv",
            mime="text/csv",
        )
        d2.download_button(
            label="Markdown Raporunu İndir",
            data=svc.render_markdown_summary(res, include_technical=True).encode("utf-8"),
            file_name=f"rapor_{pid}_{horizon}g_{res.model_name}.md",
            mime="text/markdown",
        )


# =============================================================================
# 3. BAĞIMSIZ MOD: KENDİ VERİNİ YÜKLE (CSV)
# =============================================================================
@st.cache_data(show_spinner=False)
def _cached_sample_csv() -> bytes:
    return generate_sample_csv(n_days=180)


def render_custom_csv_mode() -> None:
    st.title("Talep Tahmini ve Analitik Arayüz Sistemi")
    st.caption(
        "Kendi Verini Yükle (CSV) • Tarih ve günlük satış sütunlarını içeren herhangi bir CSV dosyasını yükleyerek saniyeler içinde talep tahmini üretin."
    )

    h_col1, h_col2 = st.columns([3, 1.2])
    with h_col1:
        st.markdown(
            "Sistem, virgül (`,`) veya noktalı virgül (`;`) ayırıcılarını otomatik algılar; tekrarlı günleri toplar, eksik günleri sıfırlar ve tek-değişkenli zaman serisi modelleriyle ileriye dönük tahmin üretir."
        )
    with h_col2:
        st.download_button(
            label="Örnek CSV Şablonu İndir",
            data=_cached_sample_csv(),
            file_name="ornek_gunluk_talep_180gun.csv",
            mime="text/csv",
            use_container_width=True,
        )

    uploaded = st.file_uploader("CSV dosyanızı yükleyin (yalnızca .csv)", type=["csv"], key="custom_csv_uploader")
    if uploaded is None:
        st.info("Başlamak için yukarıdan bir `.csv` dosyası yükleyin veya sağ üstten 180 günlük örnek şablonu indirip test edin.")
        return

    try:
        raw_df = read_csv_safely(uploaded.getvalue())
    except ValueError as exc:
        show_user_error_dialog(
            "CSV Dosyası Okunamadı",
            str(exc),
            "Örnek şablonu indirip sütun yapısını (date, demand) kontrol edebilirsiniz.",
            severity="error",
        )
        return
    except Exception:
        show_user_error_dialog(UNEXPECTED_ERROR_TITLE, UNEXPECTED_ERROR_MSG, UNEXPECTED_ERROR_SUGGESTION)
        return

    default_date_col, default_val_col = guess_default_columns(raw_df)
    all_cols = list(raw_df.columns)

    c1, c2, c3, c4 = st.columns(4)
    date_col = c1.selectbox(
        "Tarih Sütunu",
        options=all_cols,
        index=all_cols.index(default_date_col),
        key="csv_date_col",
    )
    val_col = c2.selectbox(
        "Talep / Satış Sütunu",
        options=all_cols,
        index=all_cols.index(default_val_col),
        key="csv_val_col",
    )
    horizon = c3.selectbox(
        "Tahmin Ufku (Gün)",
        options=[7, 14, 28],
        index=1,
        format_func=lambda d: f"{d} Gün",
        key="csv_horizon",
    )

    try:
        prepared = prepare_daily_series(raw_df, date_col=date_col, value_col=val_col)
    except ValueError as exc:
        show_user_error_dialog(
            "Veri Doğrulama Uyarısı",
            str(exc),
            "Tarih sütununun geçerli tarih formatında, talep sütununun sayısal ve en az 28 günlük olduğundan emin olun.",
            severity="warning",
        )
        return
    except Exception:
        show_user_error_dialog(UNEXPECTED_ERROR_TITLE, UNEXPECTED_ERROR_MSG, UNEXPECTED_ERROR_SUGGESTION)
        return

    model_options = get_available_models_for_length(prepared.n_days)
    model_name = c4.selectbox(
        "Model Seçimi",
        options=model_options,
        index=0,
        key="csv_model",
    )
    if prepared.n_days < MIN_SARIMA_DAYS:
        st.caption(f"Not: `SARIMA_Weekly` en az {MIN_SARIMA_DAYS} günlük veri gerektirir (mevcut: {prepared.n_days} gün).")

    try:
        with st.spinner(f"{model_name} modeli ile {horizon} günlük tahmin hesaplanıyor..."):
            res = forecast_custom_series(prepared=prepared, horizon=int(horizon), model_name=model_name, history_days=60)
    except ValueError as exc:
        show_user_error_dialog("Tahmin Oluşturulamadı", str(exc), UNEXPECTED_ERROR_SUGGESTION, severity="warning")
        return
    except Exception:
        show_user_error_dialog(UNEXPECTED_ERROR_TITLE, UNEXPECTED_ERROR_MSG, UNEXPECTED_ERROR_SUGGESTION)
        return

    # 4 KPI Kartı (Son Kullanıcı Modu ile aynı temiz tasarım)
    k1, k2, k3, k4 = st.columns(4)
    with k1.container(border=True):
        st.metric(f"Beklenen Toplam Talep ({res.horizon} Gün)", f"{res.total_expected:,.1f}")
        st.caption(f"Senaryo aralığı: {res.total_conservative:,.1f} – {res.total_high:,.1f}")
    with k2.container(border=True):
        st.metric("En Yoğun Beklenen Gün", f"{res.peak_date.strftime('%d.%m.%Y')}")
        st.caption(f"{res.peak_day_name} • {res.peak_value:,.1f}")
    with k3.container(border=True):
        st.metric(f"Önceki {res.horizon} Güne Göre Değişim", f"{res.pct_change_vs_prev:+.1f}%")
        st.caption(f"Önceki dönem: {res.prev_period_total:,.1f}")
    with k4.container(border=True):
        st.metric("Yüklenen Veri Özeti", f"{prepared.n_days} Gün")
        st.caption(f"{prepared.date_min.strftime('%Y-%m-%d')} .. {prepared.date_max.strftime('%Y-%m-%d')}")

    # İnteraktif Plotly Grafiği (Tema #3 Koyu)
    with st.container(border=True):
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=res.history_df["date"],
                y=res.history_df["demand"],
                mode="lines",
                name="Son 60 Gün Gerçekleşen Satış",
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
                name="Temkinli – Yüksek Talep Bandı",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=res.forecast_df["date"],
                y=res.forecast_df["expected"],
                mode="lines+markers",
                name=f"Beklenen Tahmin ({res.model_name})",
                line=dict(color="#10B981", width=2.8),
            )
        )
        add_forecast_start_vline(fig, res.forecast_df["date"].iloc[0].strftime("%Y-%m-%d"))
        apply_dark_layout(
            fig,
            f"Özel CSV Verisi — Son 60 Gün ve Önümüzdeki {res.horizon} Günlük Talep Tahmini ({res.model_name})",
            "Tarih",
            "Günlük Talep",
        )
        fig.update_layout(legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1))
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Günlük Tahmin ve Senaryo Tablosu")
    table_df = res.forecast_df.copy()
    table_df["Tarih"] = table_df["date"].dt.strftime("%Y-%m-%d")
    table_df = table_df[["Tarih", "day_name", "conservative", "expected", "high"]].rename(
        columns={
            "day_name": "Gün Adı",
            "conservative": "Temkinli",
            "expected": "Beklenen",
            "high": "Yüksek Talep",
        }
    )
    st.dataframe(table_df, use_container_width=True, hide_index=True)

    st.download_button(
        label="Tahmin Sonuçlarını İndir (CSV)",
        data=table_df.to_csv(index=False).encode("utf-8"),
        file_name=f"ozel_csv_tahmin_{res.horizon}gun_{res.model_name}.csv",
        mime="text/csv",
    )


def main() -> None:
    inject_custom_css()
    svc = get_service()

    with st.sidebar:
        st.markdown("### Arayüz Modu")
        mode = st.radio(
            "Görünüm Seçin",
            options=["Son Kullanıcı Modu", "Uzman Analitik Modu", "Kendi Verini Yükle (CSV)"],
            index=0,
            label_visibility="collapsed",
        )

    if mode == "Son Kullanıcı Modu":
        render_end_user_mode(svc)
    elif mode == "Uzman Analitik Modu":
        render_expert_mode(svc)
    else:
        render_custom_csv_mode()


if __name__ == "__main__":
    main()
