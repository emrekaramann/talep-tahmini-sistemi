#!/usr/bin/env python3
"""
Aşama 4: 5 ürün x 3 ufuk (7, 14, 28 gün) x 12 fold Expanding Window Walk-Forward
model kıyaslama, rapor ve grafik üretim scripti.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.walk_forward import DEFAULT_HORIZONS, run_walk_forward_for_product

MODEL_ORDER = [
    "Naive",
    "SeasonalNaive_7",
    "MovingAverage_7",
    "HoltWinters_Add7",
    "SARIMA_Weekly",
    "RandomForest_Direct",
    "XGBoost_Direct",
]


def plot_wape_comparison(results_df: pd.DataFrame, out_path: Path) -> None:
    """Ürün bazında 7, 14, 28 günlük pooled WAPE (%) karşılaştırma çubuk grafiği."""
    products = sorted(results_df["product_id"].unique())
    horizons = sorted(results_df["horizon"].unique())

    fig, axes = plt.subplots(1, len(horizons), figsize=(18, 5.8), sharey=True)
    if len(horizons) == 1:
        axes = [axes]

    x = np.arange(len(products))
    width = 0.11
    colors = ["#7f7f7f", "#1f77b4", "#aec7e8", "#ff7f0e", "#d62728", "#2ca02c", "#9467bd"]

    for ax, h in zip(axes, horizons):
        sub = results_df.loc[results_df["horizon"] == h]
        for idx, mname in enumerate(MODEL_ORDER):
            vals = []
            for pid in products:
                row = sub.loc[(sub["product_id"] == pid) & (sub["model"] == mname)]
                vals.append(float(row["wape_pooled"].iloc[0]) * 100.0 if len(row) else np.nan)
            offset = (idx - (len(MODEL_ORDER) - 1) / 2.0) * width
            ax.bar(x + offset, vals, width=width, label=mname, color=colors[idx])

        ax.set_title(f"Ufuk: {h} Gün (Pooled WAPE %)")
        ax.set_xticks(x)
        ax.set_xticklabels(products, rotation=15)
        ax.grid(True, axis="y", alpha=0.3)
        if ax is axes[0]:
            ax.set_ylabel("WAPE (%) — Düşük Daha İyi")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, fontsize=8.5, frameon=True)
    fig.suptitle("5 Ürün × 7 Model — Pooled WAPE (%) Karşılaştırması (12-Fold Walk-Forward)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample_28d_backtest(
    results_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    out_path: Path,
    sample_fold: int = 7,
) -> None:
    """Örnek 28 günlük backtest penceresinde (Fold 7: yaz dönemi) Gerçek vs En İyi 2 Model + SeasonalNaive_7."""
    products = sorted(results_df["product_id"].unique())
    fig, axes = plt.subplots(3, 2, figsize=(15, 11))
    axes_flat = axes.flatten()

    for i, pid in enumerate(products):
        ax = axes_flat[i]
        sub_res = results_df.loc[(results_df["product_id"] == pid) & (results_df["horizon"] == 28)]
        top_models = sub_res.sort_values("wape_pooled")["model"].head(2).tolist()
        plot_models = list(dict.fromkeys(top_models + ["SeasonalNaive_7"]))

        sub_p = preds_df.loc[
            (preds_df["product_id"] == pid)
            & (preds_df["horizon"] == 28)
            & (preds_df["fold_id"] == sample_fold)
        ].copy()
        sub_p["date"] = pd.to_datetime(sub_p["date"])

        actual = sub_p.loc[sub_p["model"] == plot_models[0]].sort_values("date")
        ax.plot(actual["date"], actual["y_true"], color="black", lw=2.2, marker="o", ms=3.5, label="Gerçek (kg)")

        style_map = [("#2ca02c", "-", 1.9), ("#d62728", "--", 1.7), ("#1f77b4", ":", 1.5)]
        for idx, mname in enumerate(plot_models):
            mp = sub_p.loc[sub_p["model"] == mname].sort_values("date")
            c, ls, lw = style_map[idx % len(style_map)]
            wape_val = float(sub_res.loc[sub_res["model"] == mname, "wape_pooled"].iloc[0]) * 100.0
            ax.plot(mp["date"], mp["y_pred"], color=c, ls=ls, lw=lw, label=f"{mname} (WAPE={wape_val:.1f}%)")

        d_start = actual["date"].min().strftime("%Y-%m-%d")
        d_end = actual["date"].max().strftime("%Y-%m-%d")
        ax.set_title(f"{pid} — Fold {sample_fold} ({d_start} .. {d_end})")
        ax.set_ylabel("Talep (kg)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    axes_flat[5].axis("off")
    fig.suptitle(f"Örnek 28 Günlük Walk-Forward Backtest (Fold {sample_fold}): Gerçek vs En İyi Modeller", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_benchmark_report(
    results_df: pd.DataFrame,
    results_csv: Path,
    preds_parquet: Path,
    wape_fig: Path,
    backtest_fig: Path,
) -> str:
    lines: List[str] = [
        "# Talep Tahmini ve Analitik Arayüz Sistemi – Aşama 4: Model Karşılaştırma ve Walk-Forward Doğrulama Raporu",
        "",
        "## 1. Deney Tasarımı ve Veri Sızıntısı Önleme Stratejisi",
        "- **Veri Seti:** `data/processed/clean_daily_demand.parquet` (5 temiz ürün × 1.096 gün = 5.480 satır)",
        "- **Doğrulama Yöntemi:** Kronolojik **Expanding Window Walk-Forward Validation**",
        "  - Başlangıç eğitim penceresi: `2020-01-01` – `2021-12-31` (731 gün)",
        "  - Değerlendirme dönemi: `2022` yılı üzerinde **28 günlük adımlarla 12 fold** (`Fold 1..12`, her fold'da `train_max_date < test_min_date`)",
        "  - Değerlendirilen tahmin ufukları: **7, 14 ve 28 gün**",
        "- **ML Çok Adımlı Tahmin Stratejisi (`Direct Horizon-Safe`):**",
        "  - `RandomForest_Direct` ve `XGBoost_Direct` modelleri her ufuk (`h = 7, 14, 28`) için ayrı eğitilir.",
        "  - `demand_kg`, `points_of_distribution` ve `returns_ratio` değişkenlerinden türetilen tüm lag ve hareketli istatistik öznitelikleri **en az `h` gün geriye kaydırılır (`shift >= h`)**; böylece test dönemindeki (`t0+1 .. t0+h`) hiçbir gerçek gözlem öznitelik matrisine sızmaz.",
        "  - Geleceğe dönük yalnızca bilinen takvim döngüleri (`dayofweek`, `month`, `dayofyear`, `is_weekend`, `sin/cos`) ve kapalı tatil bayrağı (`is_holiday_closed`) kullanılır.",
        "  - Tüm model çıktıları fiziksel talep kısıtı gereği `0.0`'a kırpılır (`demand >= 0`).",
        "",
        "## 2. Ürün × Ufuk Bazında En İyi Modeller (Pooled WAPE ve MASE)",
        "",
        "| Ürün | Ufuk (Gün) | En İyi Model (WAPE) | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | En İyi Model (MASE) |",
        "|---|---:|---|---:|---:|---:|---|",
    ]

    for pid in sorted(results_df["product_id"].unique()):
        for h in sorted(results_df["horizon"].unique()):
            sub = results_df.loc[(results_df["product_id"] == pid) & (results_df["horizon"] == h)]
            best_w = sub.sort_values("wape_pooled").iloc[0]
            best_m = sub.sort_values("mase_pooled").iloc[0]
            lines.append(
                f"| `{pid}` | {h} | **{best_w['model']}** | "
                f"{best_w['wape_pooled'] * 100:.2f}% | {best_w['wape_fold_mean'] * 100:.2f}% | "
                f"{best_w['mase_pooled']:.3f} | **{best_m['model']}** ({best_m['mase_pooled']:.3f}) |"
            )

    lines.extend(
        [
            "",
            "## 3. Tüm Ürünler Ortalamasında Model Özeti ve Çalışma Süreleri",
            "",
            "| Model | Ufuk 7g Ort. WAPE (%) | Ufuk 14g Ort. WAPE (%) | Ufuk 28g Ort. WAPE (%) | Ufuk 28g Ort. MASE | Ort. Çalışma Süresi (sn/fold) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for mname in MODEL_ORDER:
        sub_m = results_df.loc[results_df["model"] == mname]
        w7 = sub_m.loc[sub_m["horizon"] == 7, "wape_pooled"].mean() * 100.0
        w14 = sub_m.loc[sub_m["horizon"] == 14, "wape_pooled"].mean() * 100.0
        w28 = sub_m.loc[sub_m["horizon"] == 28, "wape_pooled"].mean() * 100.0
        m28 = sub_m.loc[sub_m["horizon"] == 28, "mase_pooled"].mean()
        rt = sub_m["avg_fit_predict_sec"].mean()
        lines.append(f"| `{mname}` | {w7:.2f}% | {w14:.2f}% | {w28:.2f}% | {m28:.3f} | {rt:.4f} |")

    lines.extend(["", "## 4. Detaylı Ürün × Ufuk Karşılaştırma Tabloları", ""])
    for pid in sorted(results_df["product_id"].unique()):
        lines.append(f"### `{pid}`")
        lines.append("")
        lines.append("| Ufuk | Model | Pooled MAE | Pooled RMSE | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | Fold Ort. MASE | Süre (sn/fold) |")
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
        sub_p = results_df.loc[results_df["product_id"] == pid].copy()
        for h in sorted(sub_p["horizon"].unique()):
            sub_h = sub_p.loc[sub_p["horizon"] == h].sort_values("wape_pooled")
            for _, r in sub_h.iterrows():
                lines.append(
                    f"| {int(r['horizon'])} | `{r['model']}` | {r['mae_pooled']:.2f} | {r['rmse_pooled']:.2f} | "
                    f"{r['wape_pooled'] * 100:.2f}% | {r['wape_fold_mean'] * 100:.2f}% | "
                    f"{r['mase_pooled']:.3f} | {r['mase_fold_mean']:.3f} | {r['avg_fit_predict_sec']:.4f} |"
                )
        lines.append("")

    lines.extend(
        [
            "## 5. Üretilen Çıktı Dosyaları",
            f"- **Detaylı Metrikler (CSV):** `{results_csv}`",
            f"- **Fold Bazlı Tahminler (Parquet):** `{preds_parquet}`",
            f"- **WAPE Karşılaştırma Grafiği:** `{wape_fig}`",
            f"- **Örnek 28 Günlük Backtest Grafiği:** `{backtest_fig}`",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    clean_path = PROJECT_ROOT / "data" / "processed" / "clean_daily_demand.parquet"
    if not clean_path.exists():
        raise FileNotFoundError(f"Temiz veri seti bulunamadı: {clean_path}")

    df = pd.read_parquet(clean_path)
    df["date"] = pd.to_datetime(df["date"])

    all_results: List[pd.DataFrame] = []
    all_preds: List[pd.DataFrame] = []

    for pid in sorted(df["product_id"].unique()):
        print(f"[Benchmark] {pid} çalıştırılıyor (7 model x 12 fold x {DEFAULT_HORIZONS})...")
        pdf = df.loc[df["product_id"] == pid].copy()
        res_df, pred_df = run_walk_forward_for_product(pdf, horizons=DEFAULT_HORIZONS)
        all_results.append(res_df)
        all_preds.append(pred_df)

    results_df = pd.concat(all_results, ignore_index=True)
    preds_df = pd.concat(all_preds, ignore_index=True)

    results_csv = PROJECT_ROOT / "data" / "processed" / "benchmark_results.csv"
    preds_parquet = PROJECT_ROOT / "data" / "processed" / "benchmark_predictions.parquet"
    report_md_path = PROJECT_ROOT / "reports" / "asama4_model_karsilastirma_raporu.md"
    wape_fig = PROJECT_ROOT / "reports" / "figures" / "wape_model_karsilastirma.png"
    backtest_fig = PROJECT_ROOT / "reports" / "figures" / "ornek_28gun_backtest.png"

    results_df.to_csv(results_csv, index=False)
    preds_df.to_parquet(preds_parquet, index=False)

    plot_wape_comparison(results_df, wape_fig)
    plot_sample_28d_backtest(results_df, preds_df, backtest_fig, sample_fold=7)

    report_text = render_benchmark_report(results_df, results_csv, preds_parquet, wape_fig, backtest_fig)
    report_md_path.write_text(report_text, encoding="utf-8")

    print(f"Metrikler kaydedildi  : {results_csv}")
    print(f"Tahminler kaydedildi  : {preds_parquet}")
    print(f"Rapor kaydedildi      : {report_md_path}")
    print(f"WAPE grafiği          : {wape_fig}")
    print(f"Backtest grafiği      : {backtest_fig}")


if __name__ == "__main__":
    main()
