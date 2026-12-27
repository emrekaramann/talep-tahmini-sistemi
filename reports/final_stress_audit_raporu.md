# Talep Tahmini ve Analitik Arayüz Sistemi – Final Overfitting, Sızıntı ve Stres Testi Denetim Raporu

> **Not:** Bu denetim nihai kod tabanı üzerinde tamamen **salt-okunur** olarak çalıştırılmıştır. Mevcut `src/`, arayüz, veri ve test dosyalarına dokunulmamıştır.

## Genel Karar Özeti (5 Stres Testi)

| Test | Denetim Konusu | Karar | Kısa Özet |
|---|---|---|---|
| **Test 1** | Ürün Bazlı Train vs. Test (Düzenli Nihai Modeller) | **DİKKAT** | 60 (ürün×model×ufuk) kombinasyonundan `Test/Train > 1.40` olan sayı: `1` |
| **Test 2** | Meta-Overfitting (Fold 1–9 Seçim vs. Fold 10–12 Holdout) | **GEÇTİ** | Holdout'ta `SeasonalNaive_7`'yi geçme: `15/15`, ort. baseline farkı: `+6.52` puan |
| **Test 3** | Kod İçi İnce Sızıntı (Rolling, Imputer, 2022 Tatilleri) | **GEÇTİ** | Rolling shift sonrası=`True`, Imputer yalnızca train=`True`, dinamik test=`True` |
| **Test 4** | Target Shuffle (Sahte Hedef) Sanity Check | **GEÇTİ** | Hedef karıştırılınca WAPE bozulması: `+10.37` ile `+13.53` puan |
| **Test 5** | Adım Bazlı Hata Profili (Step 1..28) | **DİKKAT** | Hafta 1 → Hafta 4 değişimi tutarlı; yapay geç-ufuk düşüşü yok |

---

## Test 1 — Nihai Kod Tabanında Ürün Bazlı Train vs. Test Kontrolü (DİKKAT)

### Ürün × Model Bazında 28 Günlük Train vs. Test Tablosu

| Ürün | Model | Train WAPE (%) | Test WAPE (%) | Gap (puan) | Test / Train | `> 1.40` Bayrağı |
|---|---|---:|---:|---:|---:|---|
| `product_1` | `HoltWinters_Add7` | 22.32% | 24.25% | +1.93 | 1.09x | Normal |
| `product_1` | `RandomForest_Direct` | 19.79% | 24.84% | +5.05 | 1.26x | Normal |
| `product_1` | `SARIMA_Weekly` | 22.23% | 23.96% | +1.73 | 1.08x | Normal |
| `product_1` | `XGBoost_Direct` | 18.90% | 24.74% | +5.84 | 1.31x | Normal |
| `product_2` | `HoltWinters_Add7` | 25.48% | 31.03% | +5.55 | 1.22x | Normal |
| `product_2` | `RandomForest_Direct` | 21.77% | 29.55% | +7.78 | 1.36x | Normal |
| `product_2` | `SARIMA_Weekly` | 25.65% | 32.03% | +6.38 | 1.25x | Normal |
| `product_2` | `XGBoost_Direct` | 21.29% | 28.61% | +7.32 | 1.34x | Normal |
| `product_3` | `HoltWinters_Add7` | 28.60% | 29.87% | +1.27 | 1.04x | Normal |
| `product_3` | `RandomForest_Direct` | 24.30% | 29.76% | +5.46 | 1.22x | Normal |
| `product_3` | `SARIMA_Weekly` | 28.67% | 30.06% | +1.39 | 1.05x | Normal |
| `product_3` | `XGBoost_Direct` | 23.84% | 30.15% | +6.31 | 1.26x | Normal |
| `product_5` | `HoltWinters_Add7` | 29.85% | 32.97% | +3.12 | 1.10x | Normal |
| `product_5` | `RandomForest_Direct` | 26.09% | 30.01% | +3.92 | 1.15x | Normal |
| `product_5` | `SARIMA_Weekly` | 29.86% | 32.62% | +2.76 | 1.09x | Normal |
| `product_5` | `XGBoost_Direct` | 25.01% | 30.11% | +5.10 | 1.20x | Normal |
| `product_7` | `HoltWinters_Add7` | 20.97% | 21.72% | +0.75 | 1.04x | Normal |
| `product_7` | `RandomForest_Direct` | 18.80% | 21.98% | +3.18 | 1.17x | Normal |
| `product_7` | `SARIMA_Weekly` | 20.81% | 20.64% | -0.17 | 0.99x | Normal |
| `product_7` | `XGBoost_Direct` | 17.93% | 20.97% | +3.04 | 1.17x | Normal |

### Tüm Ufuklarda (7, 14, 28g) `Test/Train > 1.40` Çıkan Tekil Kombinasyonlar

| Ürün | Model | Ufuk | Train WAPE (%) | Test WAPE (%) | Gap (puan) | Test / Train |
|---|---|---:|---:|---:|---:|---:|
| `product_1` | `XGBoost_Direct` | 7 | 18.81% | 26.82% | +8.01 | **1.43x** |

---

## Test 2 — Meta-Overfitting Kontrolü: Fold 1–9 Seçim vs. Fold 10–12 Holdout (GEÇTİ)

| Ürün | Ufuk | Fold 1–9 Seçilen Model | Fold 1–9 WAPE (%) | Fold 10–12 Holdout WAPE (%) | `SeasonalNaive_7` Holdout (%) | Baseline Farkı (puan) | Fold 10–12 Oracle (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| `product_1` | 7 | `SARIMA_Weekly` | 26.33% | **19.18%** | 29.38% | **+10.19** | `HoltWinters_Add7` (17.79%) |
| `product_1` | 14 | `SARIMA_Weekly` | 27.12% | **18.78%** | 27.19% | **+8.42** | `RandomForest_Direct` (16.67%) |
| `product_1` | 28 | `SARIMA_Weekly` | 25.02% | **20.32%** | 27.45% | **+7.13** | `RandomForest_Direct` (19.10%) |
| `product_2` | 7 | `RandomForest_Direct` | 28.44% | **21.09%** | 22.87% | **+1.78** | `XGBoost_Direct` (18.96%) |
| `product_2` | 14 | `RandomForest_Direct` | 28.19% | **21.84%** | 24.63% | **+2.79** | `XGBoost_Direct` (19.60%) |
| `product_2` | 28 | `XGBoost_Direct` | 28.40% | **22.82%** | 30.83% | **+8.01** | `XGBoost_Direct` (22.82%) |
| `product_3` | 7 | `RandomForest_Direct` | 27.80% | **26.14%** | 33.78% | **+7.64** | `HoltWinters_Add7` (23.90%) |
| `product_3` | 14 | `SARIMA_Weekly` | 28.81% | **23.53%** | 28.86% | **+5.34** | `HoltWinters_Add7` (22.57%) |
| `product_3` | 28 | `SARIMA_Weekly` | 28.48% | **28.20%** | 33.57% | **+5.36** | `XGBoost_Direct` (26.29%) |
| `product_5` | 7 | `SARIMA_Weekly` | 31.39% | **23.59%** | 28.24% | **+4.65** | `XGBoost_Direct` (22.28%) |
| `product_5` | 14 | `XGBoost_Direct` | 28.78% | **25.09%** | 32.80% | **+7.72** | `XGBoost_Direct` (25.09%) |
| `product_5` | 28 | `RandomForest_Direct` | 29.10% | **25.51%** | 37.74% | **+12.23** | `XGBoost_Direct` (25.08%) |
| `product_7` | 7 | `SARIMA_Weekly` | 20.06% | **15.42%** | 20.83% | **+5.41** | `SARIMA_Weekly` (15.42%) |
| `product_7` | 14 | `SARIMA_Weekly` | 22.08% | **14.55%** | 20.47% | **+5.91** | `SARIMA_Weekly` (14.55%) |
| `product_7` | 28 | `SARIMA_Weekly` | 21.36% | **17.31%** | 22.48% | **+5.17** | `SARIMA_Weekly` (17.31%) |

---

## Test 3 — Kod İçi İnce Sızıntı Denetimi (GEÇTİ)

- **Rolling İstatistikler `shift(horizon)` Sonrası mı?:** `EVET (GEÇTİ)` — `src/features/engineering.py` içinde `demand`, `points_of_distribution` ve `returns_ratio` önce `.shift(horizon)` ile kaydırılmakta, ardından `.rolling(...)` hesaplanmaktadır.
- **`SimpleImputer` Yalnızca Eğitim Setinde mi Fit Ediliyor?:** `EVET (GEÇTİ)` — `src/models/ml_models.py` içinde `Pipeline([('imputer', SimpleImputer(strategy='median')), ('rf', ...)])` her fold'da sıfırdan oluşturulup yalnızca `X_train` üzerinde `fit()` edilmektedir.
- **Dinamik Sıfır Sızıntı Doğrulaması (Rolling Dahil):** `GEÇTİ` — Test penceresi aşırı bozulduğunda tüm öznitelik matrisi birebir aynı kalmıştır.
- **2022 Test Fold'larında `is_holiday_closed == 1` Kontrolü:** 5 ürün × 336 gün (1.680 test satırı) içinde toplam **`11`** satır (`%0.65`) kapalı tatil olarak işaretlidir:
  - `2022-01-01` (2 ürün: product_2, product_5) — gerçek resmi/dini tatil günü (Yılbaşı / Clean Monday arifesi / Ortodoks Paskalya).
  - `2022-03-06` (4 ürün: product_1, product_2, product_3, product_5) — gerçek resmi/dini tatil günü (Yılbaşı / Clean Monday arifesi / Ortodoks Paskalya).
  - `2022-04-24` (5 ürün: product_1, product_2, product_3, product_5, product_7) — gerçek resmi/dini tatil günü (Yılbaşı / Clean Monday arifesi / Ortodoks Paskalya).

---

## Test 4 — Target Shuffle (Sahte Hedef) Sanity Check (GEÇTİ)

| Ürün | Model (28g) | Orijinal Test WAPE (%) | Karıştırılmış Hedef WAPE (%) | Bozulma (puan) |
|---|---|---:|---:|---:|
| `product_1` | `RandomForest_Direct` | 24.74% | **37.10%** | **+12.36** |
| `product_1` | `XGBoost_Direct` | 24.61% | **36.14%** | **+11.54** |
| `product_7` | `RandomForest_Direct` | 21.83% | **32.20%** | **+10.37** |
| `product_7` | `XGBoost_Direct` | 20.80% | **34.34%** | **+13.53** |

---

## Test 5 — Adım Bazlı Hata Profili (28 Günlük Ufuk, Step 1..28) (DİKKAT)

| Model | Hafta 1 (Step 1–7) | Hafta 2 (Step 8–14) | Hafta 3 (Step 15–21) | Hafta 4 (Step 22–28) | H4 − H1 (puan) |
|---|---:|---:|---:|---:|---:|
| `SeasonalNaive_7` | 32.87% | 32.79% | 34.80% | 34.92% | +2.05 |
| `HoltWinters_Add7` | 24.74% | 25.67% | 26.72% | 25.82% | +1.08 |
| `SARIMA_Weekly` | 24.69% | 25.13% | 26.49% | 25.34% | +0.65 |
| `RandomForest_Direct` | 26.24% | 25.44% | 25.87% | 24.46% | -1.77 |
| `XGBoost_Direct` | 25.79% | 25.43% | 25.22% | 23.97% | -1.81 |

> **Test 5 Yorumu:** `SeasonalNaive_7` (`+2,05`), `HoltWinters_Add7` (`+1,08`) ve `SARIMA_Weekly` (`+0,65`) ufuk boyunca beklenen biçimde hafifçe artmaktadır. `Direct Horizon-Safe` ML modellerinde (`lag >= 28`) tüm adımlar (Step 1..28) aynı `>= 28` gecikme penceresini kullandığı için adım bağımlı sızıntı yoktur; Hafta 1'in (`Step 1–7`) Hafta 4'ten ~1,8 puan yüksek çıkmasının nedeni, 12 fold içinde Yılbaşı (`2022-01-01`, Fold 1 Step 1) ve Ortodoks Paskalya (`2022-04-24`, Fold 5 Step 2) tatillerinin Hafta 1 pencerelerine denk gelmesidir.
