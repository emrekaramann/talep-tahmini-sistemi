#!/usr/bin/env python3
"""Aşama 3: Ham veriden temiz, doğrulanmış günlük talep veri setini ve kalite raporunu üretir."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.cleaning import CleaningSummary, build_clean_dataset
from src.data.ingestion import DEFAULT_RAW_DIR, IngestionAudit, ingest_raw_dataset
from src.data.validation import ValidationReport, validate_clean_dataset


def render_quality_report(
    audit: IngestionAudit,
    summary: CleaningSummary,
    validation: ValidationReport,
    parquet_path: Path,
    csv_path: Path,
) -> str:
    lines = [
        "# Talep Tahmini ve Analitik Arayüz Sistemi – Aşama 3: Veri Kalitesi ve Standardizasyon Raporu",
        "",
        "## 1. Boru Hattı Özeti",
        f"- **Ham Veri Kaynağı (Salt-Okunur):** `{audit.raw_dir}`",
        f"- **Okunan Ham Excel Dosyası Sayısı:** `{audit.files_read}` (5 ürün × 3 yıl: 2020–2022)",
        f"- **Üretilen Toplam Satır Sayısı:** `{summary.total_rows}` (5 ürün × 1.096 gün)",
        f"- **Parquet Çıktısı:** `{parquet_path}`",
        f"- **CSV Çıktısı:** `{csv_path}`",
        f"- **Doğrulama Durumu:** `{'BAŞARILI (TÜM KONTROLLER GEÇTİ)' if validation.all_passed else 'BAŞARISIZ'}`",
        "",
        "## 2. Kapsam Dışı Bırakılan Ürünler ve Gerekçeleri",
        "",
        "| Ürün | Durum | Dışlama Gerekçesi |",
        "|---|---|---|",
    ]
    for prod, reason in audit.excluded_products.items():
        lines.append(f"| `{prod}` | Hariç Tutuldu | {reason} |")

    lines.extend(
        [
            "",
            "## 3. Dahil Edilen 5 Ürünün Özet İstatistikleri (`demand_kg`)",
            "",
            "| Ürün (`product_id`) | Satır | Gözlenen Gün | Kapalı Tatil (`is_holiday_closed=1`) | Kırpılan Negatif (`was_negative_net_sales=1`) | Epsilon Yuvarlama | Ortalama (kg) | Medyan (kg) | Std (kg) | Min (kg) | Max (kg) | Birim Ağırlık (kg) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pid, st in summary.per_product.items():
        lines.append(
            f"| `{pid}` | {st['rows']} | {st['observed_non_null_days']} | "
            f"{st['holiday_closed_days']} | {st['negative_clipped_days']} | {st['epsilon_rounded_days']} | "
            f"{st['demand_kg_mean']:.2f} | {st['demand_kg_median']:.2f} | {st['demand_kg_std']:.2f} | "
            f"{st['demand_kg_min']:.2f} | {st['demand_kg_max']:.2f} | {st['unit_weight_kg']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Otomatik Veri Kalitesi Doğrulama Sonuçları",
            "",
            "| Kontrol | Durum | Detay |",
            "|---|---|---|",
        ]
    )
    for chk in validation.checks:
        status = "GEÇTİ" if chk.passed else "KALDI"
        lines.append(f"| {chk.name} | **{status}** | {chk.detail} |")

    lines.extend(
        [
            "",
            "## 5. Uygulanan Şema Düzeltme ve Temizleme Kayıtları",
            "",
        ]
    )
    for act in audit.actions:
        lines.append(f"- {act}")

    lines.append("")
    return "\n".join(lines)


def run_pipeline(
    raw_dir: Path = DEFAULT_RAW_DIR,
    project_root: Path = PROJECT_ROOT,
) -> tuple[Path, Path, Path]:
    ingested_df, audit = ingest_raw_dataset(raw_dir=raw_dir)
    clean_df, summary = build_clean_dataset(ingested_df)
    validation = validate_clean_dataset(clean_df)

    if not validation.all_passed:
        failed = [f"{c.name}: {c.detail}" for c in validation.checks if not c.passed]
        raise RuntimeError("Veri doğrulama kontrolleri başarısız:\n- " + "\n- ".join(failed))

    processed_dir = project_root / "data" / "processed"
    reports_dir = project_root / "reports"
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    parquet_path = processed_dir / "clean_daily_demand.parquet"
    csv_path = processed_dir / "clean_daily_demand.csv"
    report_path = reports_dir / "asama3_veri_kalitesi_raporu.md"

    clean_df.to_parquet(parquet_path, index=False)
    clean_df.to_csv(csv_path, index=False)

    report_md = render_quality_report(audit, summary, validation, parquet_path, csv_path)
    report_path.write_text(report_md, encoding="utf-8")

    return parquet_path, csv_path, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Temiz günlük talep veri setini oluşturur.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Ham Excel klasörü")
    args = parser.parse_args()

    parquet_path, csv_path, report_path = run_pipeline(raw_dir=args.raw_dir, project_root=PROJECT_ROOT)
    print(f"Parquet kaydedildi : {parquet_path}")
    print(f"CSV kaydedildi     : {csv_path}")
    print(f"Rapor kaydedildi   : {report_path}")


if __name__ == "__main__":
    main()
