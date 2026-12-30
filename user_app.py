"""
Talep Tahmini ve Analitik Arayüz Sistemi — Son Kullanıcı Karar Destek Arayüzü (Streamlit)
Tema #4 (Sıcak Minimalist / Soft Light) — Teknik jargon içermez; ürün, süre ve birim seçimiyle
doğrudan planlama çıktıları sunar.
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.services.forecast_service import ForecastService
from src.services.ui_helpers import (
    UNEXPECTED_ERROR_MSG,
    UNEXPECTED_ERROR_SUGGESTION,
    UNEXPECTED_ERROR_TITLE,
    show_user_error_dialog,
)

PRODUCT_LABELS = {
    "product_1": "Ürün 1 (product_1)",
    "product_2": "Ürün 2 (product_2)",
    "product_3": "Ürün 3 (product_3)",
    "product_5": "Ürün 5 (product_5)",
    "product_7": "Ürün 7 (product_7)",
}

st.set_page_config(
    page_title="Talep Tahmini ve Analitik Arayüz Sistemi",
    page_icon="📦",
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
            padding: 0.3rem 0.8rem;
            border-radius: 999px;
            font-weight: 600;
            font-size: 0.92rem;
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


@st.cache_resource
def get_service() -> ForecastService:
    return ForecastService(project_root=PROJECT_ROOT)


@st.cache_resource(show_spinner=False)
def get_cached_forecast(
    product_id: str,
    horizon: int,
    unit_mode: str,
    history_days: int = 60,
):
    return get_service().forecast(
        product_id=product_id,
        horizon=int(horizon),
        model_name=None,
        unit_mode=unit_mode,
        history_days=history_days,
    )


def main() -> None:
    inject_custom_css()
    st.title("Talep Tahmini ve Analitik Arayüz Sistemi")
    st.caption("Sipariş ve stok planlaması için sadeleştirilmiş talep öngörü ekranı")

    svc = get_service()

    with st.sidebar:
        st.header("Planlama Seçimleri")
        selected_product = st.selectbox(
            "Ürün Seçin",
            options=svc.products,
            format_func=lambda p: PRODUCT_LABELS.get(p, p),
        )
        selected_horizon = st.radio(
            "Tahmin Süresi",
            options=[7, 14, 28],
            index=2,
            format_func=lambda d: f"{d} Gün",
            horizontal=True,
        )
        selected_unit_label = st.radio(
            "Gösterim Birimi",
            options=["Kilogram (kg)", "Tahmini Adet"],
            index=0,
        )
        unit_mode = "kg" if selected_unit_label.startswith("Kilogram") else "unit"

    try:
        with st.spinner("Talep öngörüsü hazırlanıyor..."):
            res = get_cached_forecast(
                product_id=selected_product,
                horizon=int(selected_horizon),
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

    # Karar Destek Kartları (Çerçeveli KPI Kartları)
    c1, c2, c3, c4 = st.columns(4)
    with c1.container(border=True):
        st.metric(
            f"Beklenen Toplam Talep ({res.horizon} Gün)",
            f"{res.total_expected:,.0f} {res.unit_label}",
        )
        st.caption(f"Senaryo aralığı: {res.total_conservative:,.0f} – {res.total_high:,.0f} {res.unit_label}")
    with c2.container(border=True):
        st.metric(
            "En Yoğun Beklenen Gün",
            f"{res.peak_date.strftime('%d.%m.%Y')}",
        )
        st.caption(f"{res.peak_day_name} • {res.peak_value:,.0f} {res.unit_label}")
    with c3.container(border=True):
        st.metric(
            f"Önceki {res.horizon} Güne Göre Değişim",
            f"{res.pct_change_vs_prev:+.1f}%",
        )
        st.caption(f"Önceki dönem: {res.prev_period_total:,.0f} {res.unit_label}")
    with c4.container(border=True):
        wape_pct = res.reliability.wape_pooled * 100.0
        past_accuracy = max(0.0, 100.0 - wape_pct)
        st.metric("Geçmiş Doğruluk", f"%{past_accuracy:.1f}")
        st.caption("12 dönemlik geçmiş test ortalaması")

    # Ana Grafik (Çerçeveli Kart İçinde — Koyu Tema Kontrastı)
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

        start_str = res.forecast_df["date"].iloc[0].strftime("%Y-%m-%d")
        fig.add_shape(
            type="line",
            x0=start_str,
            x1=start_str,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line=dict(color="#9CA3AF", width=1.5, dash="dash"),
        )
        fig.add_annotation(
            x=start_str,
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

        fig.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111827",
            plot_bgcolor="#111827",
            font=dict(color="#E5E7EB"),
            title=dict(
                text=f"{PRODUCT_LABELS.get(selected_product, selected_product)} — Son 60 Gün ve Önümüzdeki {res.horizon} Günlük Talep Öngörüsü",
                font=dict(color="#F9FAFB", size=15),
            ),
            xaxis=dict(
                title=dict(text="Tarih", font=dict(color="#E5E7EB")),
                gridcolor="#374151",
                linecolor="#4B5563",
                tickfont=dict(color="#D1D5DB"),
            ),
            yaxis=dict(
                title=dict(text=f"Günlük Talep ({res.unit_label})", font=dict(color="#E5E7EB")),
                gridcolor="#374151",
                linecolor="#4B5563",
                tickfont=dict(color="#D1D5DB"),
            ),
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            margin=dict(l=40, r=20, t=65, b=40),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Günlük Tahmin ve Senaryo Tablosu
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

    # Tek Tıkla İndirme Butonları
    d1, d2 = st.columns(2)
    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    md_text = svc.render_markdown_summary(res, include_technical=False)

    d1.download_button(
        label="Günlük Tahmin Tablosunu İndir (CSV)",
        data=csv_bytes,
        file_name=f"talep_tahmini_{selected_product}_{res.horizon}gun.csv",
        mime="text/csv",
    )
    d2.download_button(
        label="Özet Planlama Raporunu İndir (Markdown)",
        data=md_text.encode("utf-8"),
        file_name=f"talep_ozeti_{selected_product}_{res.horizon}gun.md",
        mime="text/markdown",
    )


if __name__ == "__main__":
    main()
