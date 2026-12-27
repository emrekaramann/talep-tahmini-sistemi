"""Üretilen temiz veri seti üzerinde otomatik veri kalitesi kontrolleri modülü."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import pandas as pd

from src.data.cleaning import DATE_END, DATE_START, OUTPUT_COLUMNS
from src.data.ingestion import INCLUDED_PRODUCTS, UNIT_WEIGHT_KG

EXPECTED_DAYS_PER_PRODUCT = 1096
EXPECTED_PRODUCTS = tuple(INCLUDED_PRODUCTS.values())
EXPECTED_TOTAL_ROWS = len(EXPECTED_PRODUCTS) * EXPECTED_DAYS_PER_PRODUCT


@dataclass
class ValidationCheck:
    name: str
    passed: bool
    detail: str


@dataclass
class ValidationReport:
    checks: List[ValidationCheck] = field(default_factory=list)

    @property
    def all_passed(self) -> bool:
        return all(c.passed for c in self.checks)


def validate_clean_dataset(df: pd.DataFrame) -> ValidationReport:
    """Temizlenmiş veri seti üzerinde zorunlu veri bütünlüğü kontrollerini çalıştırır."""
    report = ValidationReport()

    # 1. Sütun şeması kontrolü
    cols_ok = tuple(df.columns) == OUTPUT_COLUMNS
    report.checks.append(
        ValidationCheck(
            name="Standart Sütun Şeması",
            passed=cols_ok,
            detail=f"Beklenen {len(OUTPUT_COLUMNS)} sütun, bulunan: {list(df.columns)}",
        )
    )

    # 2. Toplam satır sayısı (5.480)
    rows_ok = len(df) == EXPECTED_TOTAL_ROWS
    report.checks.append(
        ValidationCheck(
            name="Toplam Satır Sayısı (5 x 1.096 = 5.480)",
            passed=rows_ok,
            detail=f"Satır sayısı = {len(df)} (beklenen: {EXPECTED_TOTAL_ROWS})",
        )
    )

    # 3. Ürün listesi (yalnızca 5 temiz ürün; product_4 ve product_6 hariç)
    actual_products = tuple(sorted(df["product_id"].unique().tolist()))
    prods_ok = actual_products == EXPECTED_PRODUCTS and "product_4" not in actual_products and "product_6" not in actual_products
    report.checks.append(
        ValidationCheck(
            name="Ürün Kapsamı (product_4 ve product_6 Hariç)",
            passed=prods_ok,
            detail=f"Bulunan ürünler: {list(actual_products)}",
        )
    )

    # 4. Yinelenen (product_id, date) yok ve her üründe tam 1.096 kesintisiz gün var
    dup_cnt = int(df.duplicated(subset=["product_id", "date"]).sum())
    expected_dates = pd.date_range(DATE_START, DATE_END, freq="D")
    calendar_ok = dup_cnt == 0
    bad_products = []
    for pid in EXPECTED_PRODUCTS:
        p_dates = pd.to_datetime(df.loc[df["product_id"] == pid, "date"]).sort_values()
        if len(p_dates) != EXPECTED_DAYS_PER_PRODUCT or not p_dates.reset_index(drop=True).equals(
            pd.Series(expected_dates)
        ):
            calendar_ok = False
            bad_products.append(pid)
    report.checks.append(
        ValidationCheck(
            name="Kesintisiz 1.096 Günlük Takvim ve Tekillik",
            passed=calendar_ok,
            detail=f"Yinelenen (product_id, date): {dup_cnt}, takvim uyuşmayan ürün: {bad_products}",
        )
    )

    # 5. demand_kg içinde NaN veya negatif değer yok
    nan_demand = int(df["demand_kg"].isna().sum())
    neg_demand = int((df["demand_kg"] < 0).sum())
    demand_ok = nan_demand == 0 and neg_demand == 0
    report.checks.append(
        ValidationCheck(
            name="demand_kg Boş ve Negatif Değer Kontrolü",
            passed=demand_ok,
            detail=f"NaN={nan_demand}, Negatif={neg_demand}",
        )
    )

    # 6. Bayrak sütunları yalnızca {0, 1} değerlerini alır
    flags_ok = (
        set(df["is_holiday_closed"].unique()).issubset({0, 1})
        and set(df["was_negative_net_sales"].unique()).issubset({0, 1})
    )
    report.checks.append(
        ValidationCheck(
            name="İkili Bayrak Alanları (0/1)",
            passed=flags_ok,
            detail=(
                f"is_holiday_closed toplam={int(df['is_holiday_closed'].sum())}, "
                f"was_negative_net_sales toplam={int(df['was_negative_net_sales'].sum())}"
            ),
        )
    )

    # 7. product_5 2022 özet satırı (33.535,2 kg) temizlenmiş olmalı
    p5_max = float(df.loc[df["product_id"] == "product_5", "demand_kg"].max())
    p5_ok = p5_max < 5000.0
    report.checks.append(
        ValidationCheck(
            name="product_5 2022 Özet Satırı Temizliği",
            passed=p5_ok,
            detail=f"product_5 maks. demand_kg = {p5_max:.2f} kg (özet satırı 33.535,20 kg hariç)",
        )
    )

    # 8. product_1 ve product_2 2020 sütun kaymaları düzeltilmiş (returns_ratio ve POD dolu)
    p1_2020 = df.loc[(df["product_id"] == "product_1") & (df["date"].dt.year == 2020)]
    p2_2020 = df.loc[(df["product_id"] == "product_2") & (df["date"].dt.year == 2020)]
    p1_ret_ok = int(p1_2020["returns_ratio"].notna().sum()) >= 360
    p2_ret_ok = int(p2_2020["returns_ratio"].notna().sum()) >= 360
    p2_pod_ok = float(p2_2020["points_of_distribution"].sum()) > 0
    shift_ok = p1_ret_ok and p2_ret_ok and p2_pod_ok
    report.checks.append(
        ValidationCheck(
            name="product_1 & product_2 (2020) Sütun Kayması Düzeltmesi",
            passed=shift_ok,
            detail=(
                f"p1_2020 returns dolu={int(p1_2020['returns_ratio'].notna().sum())}, "
                f"p2_2020 returns dolu={int(p2_2020['returns_ratio'].notna().sum())}, "
                f"p2_2020 POD ort={p2_2020['points_of_distribution'].mean():.2f}"
            ),
        )
    )

    # 9. unit_weight_kg doğrulaması
    weight_ok = all(
        (df.loc[df["product_id"] == pid, "unit_weight_kg"] == w).all()
        for pid, w in UNIT_WEIGHT_KG.items()
    )
    report.checks.append(
        ValidationCheck(
            name="Birim Ağırlık (unit_weight_kg) Eşleşmesi",
            passed=weight_ok,
            detail=f"Beklenen ağırlıklar: {UNIT_WEIGHT_KG}",
        )
    )

    return report
