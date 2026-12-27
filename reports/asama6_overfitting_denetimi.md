# Talep Tahmini ve Analitik Arayüz Sistemi – Aşama 6 (Adım 1): Ezberleme (Overfitting) ve Genelleme Denetimi Raporu

> **Not:** Bu denetim tamamen **salt-okunur** olarak yürütülmüştür. Mevcut `src/` modülleri, veri boru hattı ve Streamlit arayüzleri değiştirilmemiştir.

## 1. Mevcut ML Hiperparametre Yapılandırması (`src/models/ml_models.py`)
- **`RandomForest_Direct`:** `n_estimators=150`, `max_depth=12`, `min_samples_leaf=3`, `random_state=42`, `SimpleImputer(strategy='median')`
- **`XGBoost_Direct`:** `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `reg_lambda=1.0` (varsayılan), `random_state=42`
- **İstatistiksel Modeller:** `HoltWinters_Add7` (`trend='add'`, `damped_trend=True`, `seasonal='add'`, `seasonal_periods=7`); `SARIMA_Weekly` (`order=(1,0,1)`, `seasonal_order=(1,1,1,7)`).

## 2. A) Train (In-Sample) vs. Test (12-Fold Out-of-Sample) Karşılaştırması

### Tüm Ürünler Ortalamasında Model Bazlı Genelleme Tablosu (5 Ürün × 12 Fold)

| Model | Ufuk (Gün) | Ort. Train WAPE (%) | Ort. Test WAPE (%) | Overfitting Gap (puan) | Oran (Test / Train) | Ort. Train MAE (kg) | Ort. Test MAE (kg) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `HoltWinters_Add7` | 7 | 25.44% | 27.33% | +1.89 | 1.07x | 220.9 | 220.2 |
| `HoltWinters_Add7` | 14 | 25.44% | 27.16% | +1.72 | 1.07x | 220.9 | 228.8 |
| `HoltWinters_Add7` | 28 | 25.44% | 27.97% | +2.52 | 1.10x | 220.9 | 235.0 |
| `SARIMA_Weekly` | 7 | 25.45% | 27.55% | +2.11 | 1.08x | 220.7 | 219.8 |
| `SARIMA_Weekly` | 14 | 25.45% | 27.05% | +1.60 | 1.06x | 220.7 | 226.1 |
| `SARIMA_Weekly` | 28 | 25.45% | 27.86% | +2.41 | 1.09x | 220.7 | 232.1 |
| `RandomForest_Direct` | 7 | 12.65% | 27.56% | +14.91 | 2.18x | 110.3 | 225.0 |
| `RandomForest_Direct` | 14 | 12.83% | 27.47% | +14.64 | 2.14x | 111.6 | 232.0 |
| `RandomForest_Direct` | 28 | 12.70% | 27.34% | +14.64 | 2.15x | 110.6 | 233.7 |
| `XGBoost_Direct` | 7 | 8.45% | 28.00% | +19.55 | 3.31x | 74.6 | 230.7 |
| `XGBoost_Direct` | 14 | 8.52% | 27.87% | +19.35 | 3.27x | 75.3 | 234.9 |
| `XGBoost_Direct` | 28 | 8.37% | 27.25% | +18.89 | 3.26x | 73.6 | 230.7 |

### Ürün Bazında 28 Günlük Train vs. Test Özeti

| Ürün | Model | Train WAPE (%) | Test WAPE (%) | Gap (puan) | Oran (Test/Train) |
|---|---|---:|---:|---:|---:|
| `product_1` | `HoltWinters_Add7` | 22.32% | 24.25% | +1.94 | 1.09x |
| `product_1` | `SARIMA_Weekly` | 22.23% | 23.96% | +1.72 | 1.08x |
| `product_1` | `RandomForest_Direct` | 11.01% | 24.74% | +13.73 | 2.25x |
| `product_1` | `XGBoost_Direct` | 7.46% | 24.06% | +16.60 | 3.23x |
| `product_2` | `HoltWinters_Add7` | 25.48% | 31.03% | +5.54 | 1.22x |
| `product_2` | `SARIMA_Weekly` | 25.65% | 32.03% | +6.38 | 1.25x |
| `product_2` | `RandomForest_Direct` | 12.46% | 29.67% | +17.21 | 2.38x |
| `product_2` | `XGBoost_Direct` | 8.66% | 29.02% | +20.36 | 3.35x |
| `product_3` | `HoltWinters_Add7` | 28.60% | 29.87% | +1.28 | 1.04x |
| `product_3` | `SARIMA_Weekly` | 28.67% | 30.06% | +1.39 | 1.05x |
| `product_3` | `RandomForest_Direct` | 13.99% | 29.93% | +15.94 | 2.14x |
| `product_3` | `XGBoost_Direct` | 8.73% | 30.75% | +22.02 | 3.52x |
| `product_5` | `HoltWinters_Add7` | 29.85% | 32.97% | +3.12 | 1.10x |
| `product_5` | `SARIMA_Weekly` | 29.86% | 32.62% | +2.75 | 1.09x |
| `product_5` | `RandomForest_Direct` | 15.29% | 30.41% | +15.12 | 1.99x |
| `product_5` | `XGBoost_Direct` | 9.88% | 30.99% | +21.11 | 3.14x |
| `product_7` | `HoltWinters_Add7` | 20.97% | 21.72% | +0.75 | 1.04x |
| `product_7` | `SARIMA_Weekly` | 20.81% | 20.64% | -0.18 | 0.99x |
| `product_7` | `RandomForest_Direct` | 10.75% | 21.96% | +11.22 | 2.04x |
| `product_7` | `XGBoost_Direct` | 7.10% | 21.45% | +14.35 | 3.02x |

## 3. B) 12-Fold Kararlılık Analizi (Ürün × En İyi Model)

| Ürün | Ufuk | En İyi Model | Ort. WAPE (%) | Std (%) | Min (%) | Medyan (%) | Max (%) | En İyi Fold | En Zor Fold |
|---|---:|---|---:|---:|---:|---:|---:|---|---|
| `product_1` | 7 | `SARIMA_Weekly` | 26.46% | 15.57% | 9.92% | 19.35% | 57.06% | Fold 3 (2022-02-26) | Fold 9 (2022-08-13) |
| `product_1` | 14 | `SARIMA_Weekly` | 25.30% | 8.37% | 16.71% | 21.86% | 44.11% | Fold 8 (2022-07-16) | Fold 5 (2022-04-23) |
| `product_1` | 28 | `SARIMA_Weekly` | 23.96% | 6.45% | 14.33% | 22.85% | 36.72% | Fold 10 (2022-09-10) | Fold 3 (2022-02-26) |
| `product_2` | 7 | `RandomForest_Direct` | 27.41% | 7.14% | 18.57% | 25.22% | 39.31% | Fold 2 (2022-01-29) | Fold 4 (2022-03-26) |
| `product_2` | 14 | `HoltWinters_Add7` | 27.13% | 10.34% | 16.44% | 25.10% | 49.95% | Fold 2 (2022-01-29) | Fold 5 (2022-04-23) |
| `product_2` | 28 | `XGBoost_Direct` | 29.02% | 9.46% | 17.81% | 25.42% | 46.41% | Fold 10 (2022-09-10) | Fold 5 (2022-04-23) |
| `product_3` | 7 | `HoltWinters_Add7` | 30.13% | 14.29% | 12.53% | 27.12% | 65.88% | Fold 7 (2022-06-18) | Fold 1 (2022-01-01) |
| `product_3` | 14 | `HoltWinters_Add7` | 29.15% | 9.88% | 16.30% | 27.33% | 41.43% | Fold 11 (2022-10-08) | Fold 12 (2022-11-05) |
| `product_3` | 28 | `SARIMA_Weekly` | 30.06% | 11.03% | 15.33% | 29.96% | 53.23% | Fold 7 (2022-06-18) | Fold 12 (2022-11-05) |
| `product_5` | 7 | `SARIMA_Weekly` | 32.22% | 13.99% | 14.62% | 34.18% | 55.98% | Fold 10 (2022-09-10) | Fold 1 (2022-01-01) |
| `product_5` | 14 | `SARIMA_Weekly` | 31.52% | 13.02% | 15.43% | 30.99% | 58.95% | Fold 10 (2022-09-10) | Fold 12 (2022-11-05) |
| `product_5` | 28 | `RandomForest_Direct` | 30.41% | 8.87% | 15.36% | 29.30% | 51.04% | Fold 10 (2022-09-10) | Fold 3 (2022-02-26) |
| `product_7` | 7 | `SARIMA_Weekly` | 19.78% | 8.31% | 9.45% | 19.02% | 34.63% | Fold 6 (2022-05-21) | Fold 9 (2022-08-13) |
| `product_7` | 14 | `SARIMA_Weekly` | 20.70% | 6.00% | 11.10% | 20.26% | 32.20% | Fold 12 (2022-11-05) | Fold 5 (2022-04-23) |
| `product_7` | 28 | `SARIMA_Weekly` | 20.64% | 5.81% | 11.63% | 19.79% | 30.11% | Fold 7 (2022-06-18) | Fold 5 (2022-04-23) |

## 4. C) Artık (`y_true - y_pred`) Sapma (Bias) ve Otokorelasyon Analizi

| Ürün | Ufuk | En İyi Model | Ort. Sapma (kg) | Sapma (%) | Yön | Artık ACF lag-1 | Artık ACF lag-7 |
|---|---:|---|---:|---:|---|---:|---:|
| `product_1` | 7 | `SARIMA_Weekly` | -104.99 | -6.88% | Fazla Tahmin (Over) | -0.262 | N/A |
| `product_1` | 14 | `SARIMA_Weekly` | -65.03 | -4.11% | Fazla Tahmin (Over) | -0.031 | 0.213 |
| `product_1` | 28 | `SARIMA_Weekly` | -85.17 | -5.39% | Fazla Tahmin (Over) | 0.133 | 0.144 |
| `product_2` | 7 | `RandomForest_Direct` | -46.23 | -6.23% | Fazla Tahmin (Over) | -0.290 | N/A |
| `product_2` | 14 | `HoltWinters_Add7` | -37.27 | -5.03% | Fazla Tahmin (Over) | -0.216 | -0.021 |
| `product_2` | 28 | `XGBoost_Direct` | -61.99 | -8.31% | Fazla Tahmin (Over) | 0.058 | 0.088 |
| `product_3` | 7 | `HoltWinters_Add7` | -8.73 | -1.52% | Fazla Tahmin (Over) | -0.290 | N/A |
| `product_3` | 14 | `HoltWinters_Add7` | +8.75 | +1.48% | Eksik Tahmin (Under) | -0.167 | 0.280 |
| `product_3` | 28 | `SARIMA_Weekly` | +7.84 | +1.33% | Eksik Tahmin (Under) | 0.202 | 0.200 |
| `product_5` | 7 | `SARIMA_Weekly` | -1.02 | -0.19% | Fazla Tahmin (Over) | -0.354 | N/A |
| `product_5` | 14 | `SARIMA_Weekly` | -5.70 | -1.10% | Fazla Tahmin (Over) | -0.180 | 0.062 |
| `product_5` | 28 | `RandomForest_Direct` | +0.65 | +0.12% | Eksik Tahmin (Under) | 0.003 | 0.156 |
| `product_7` | 7 | `SARIMA_Weekly` | -10.74 | -0.99% | Fazla Tahmin (Over) | -0.186 | N/A |
| `product_7` | 14 | `SARIMA_Weekly` | +18.65 | +1.69% | Eksik Tahmin (Under) | -0.031 | 0.093 |
| `product_7` | 28 | `SARIMA_Weekly` | +48.12 | +4.29% | Eksik Tahmin (Under) | 0.186 | 0.141 |

## 5. D) Bellek-İçi Regularization (Düzenlileştirme) Deneyi (Öncesi vs. Sonrası)

Ağaç tabanlı ML modellerinde (`RandomForest_Direct` ve `XGBoost_Direct`) Train–Test WAPE farkı **> 10 puan** çıktığı için, mevcut kaynak dosyalar değiştirilmeden yalnızca bellek içinde daha güçlü düzenlileştirme test edilmiştir:
- **`RandomForest_Reg`:** `max_depth=5`, `min_samples_leaf=10`, `max_features=0.7`, `n_estimators=150`
- **`XGBoost_Reg`:** `max_depth=3`, `learning_rate=0.03`, `min_child_weight=10`, `reg_lambda=5.0`, `reg_alpha=1.0`, `subsample=0.75`, `colsample_bytree=0.75`, `n_estimators=150`

| Ufuk (Gün) | Model | Train WAPE (%) | Test WAPE (%) | Overfitting Gap (puan) | Oran (Test / Train) | Test WAPE Değişimi |
|---:|---|---:|---:|---:|---:|---:|
| 7 | `RandomForest_Direct` *(Mevcut)* | 12.65% | 27.56% | +14.91 | 2.18x | — |
| 7 | `RandomForest_Reg` *(Düzenli)* | 21.74% | 27.30% | +5.56 | 1.26x | **-0.26 puan** |
| 7 | `XGBoost_Direct` *(Mevcut)* | 8.45% | 28.00% | +19.55 | 3.31x | — |
| 7 | `XGBoost_Reg` *(Düzenli)* | 21.09% | 27.41% | +6.32 | 1.30x | **-0.59 puan** |
| 14 | `RandomForest_Direct` *(Mevcut)* | 12.83% | 27.47% | +14.64 | 2.14x | — |
| 14 | `RandomForest_Reg` *(Düzenli)* | 22.13% | 27.29% | +5.16 | 1.23x | **-0.19 puan** |
| 14 | `XGBoost_Direct` *(Mevcut)* | 8.52% | 27.87% | +19.35 | 3.27x | — |
| 14 | `XGBoost_Reg` *(Düzenli)* | 21.37% | 26.91% | +5.54 | 1.26x | **-0.96 puan** |
| 28 | `RandomForest_Direct` *(Mevcut)* | 12.70% | 27.34% | +14.64 | 2.15x | — |
| 28 | `RandomForest_Reg` *(Düzenli)* | 22.15% | 27.23% | +5.08 | 1.23x | **-0.12 puan** |
| 28 | `XGBoost_Direct` *(Mevcut)* | 8.37% | 27.25% | +18.89 | 3.26x | — |
| 28 | `XGBoost_Reg` *(Düzenli)* | 21.40% | 26.92% | +5.52 | 1.26x | **-0.34 puan** |

## 6. Bilimsel Değerlendirme ve Sonuç
- **İstatistiksel Modeller (`HoltWinters_Add7`, `SARIMA_Weekly`):** Eğitim (in-sample) ve test (out-of-sample) WAPE değerleri birbirine çok yakındır (**Gap = `+1,60` ile `+2,52` puan, Oran = `1,06x – 1,10x`**). Bu modellerde **ezberleme (overfitting) yoktur**.
- **Ağaç Tabanlı ML Modelleri (`RandomForest_Direct`, `XGBoost_Direct`):** Mevcut ayarlarla (`max_depth=12` / `max_depth=5`) eğitim setinde test setine kıyasla belirgin biçimde daha düşük hata üreterek **yüksek eğitim uyumu (`RandomForest`: Gap `+14,64–14,91` puan, `2,14x–2,18x`; `XGBoost`: Gap `+18,89–19,55` puan, `3,26x–3,31x`)** göstermektedir.
- **Regularization Etkisi:** Bellek-içi düzenlileştirme (`RandomForest_Reg`, `XGBoost_Reg`) uygulandığında **6 ufuk × model kombinasyonunun tamamında** Overfitting Gap ~%65–70 daralarak **`+5,08` ile `+6,32` puan (`1,23x–1,30x`)** aralığına gerilemiş ve aynı anda Test WAPE **`-0,12` ile `-0,96` puan** iyileşmiştir (`XGBoost_Reg` 14g: `%26,91`, 28g: `%26,92`).
- **Yıl İçi Kararlılık ve Artıklar:** En yüksek hata dönemleri dini/resmi tatil geçişlerine denk gelen **Fold 3 (`2022-02-26`, `%39,1`)**, **Fold 5 (`2022-04-23` Paskalya, `%36,1`)** ve **Fold 1 (`2022-01-01` Yılbaşı, `%33,1`)** olup, yaz/erken sonbahar (**Fold 7: `%19,3`**, **Fold 10: `%15,6`**) en kararlı dönemlerdir. 28 günlük artık `lag-7` otokorelasyonları düşüktür (`0,088 – 0,200`).

## 7. Üretilen Grafikler
- **Train vs. Test WAPE Grafiği:** `/home/emre/Desktop/talep_tahmini_sistemi/reports/figures/train_vs_test_wape.png`
- **12-Fold Kararlılık Grafiği:** `/home/emre/Desktop/talep_tahmini_sistemi/reports/figures/fold_kararlilik_boxplot.png`
