# Talep Tahmini ve Analitik Arayüz Sistemi – Aşama 4: Model Karşılaştırma ve Walk-Forward Doğrulama Raporu

## 1. Deney Tasarımı ve Veri Sızıntısı Önleme Stratejisi
- **Veri Seti:** `data/processed/clean_daily_demand.parquet` (5 temiz ürün × 1.096 gün = 5.480 satır)
- **Doğrulama Yöntemi:** Kronolojik **Expanding Window Walk-Forward Validation**
  - Başlangıç eğitim penceresi: `2020-01-01` – `2021-12-31` (731 gün)
  - Değerlendirme dönemi: `2022` yılı üzerinde **28 günlük adımlarla 12 fold** (`Fold 1..12`, her fold'da `train_max_date < test_min_date`)
  - Değerlendirilen tahmin ufukları: **7, 14 ve 28 gün**
- **ML Çok Adımlı Tahmin Stratejisi (`Direct Horizon-Safe`):**
  - `RandomForest_Direct` ve `XGBoost_Direct` modelleri her ufuk (`h = 7, 14, 28`) için ayrı eğitilir.
  - `demand_kg`, `points_of_distribution` ve `returns_ratio` değişkenlerinden türetilen tüm lag ve hareketli istatistik öznitelikleri **en az `h` gün geriye kaydırılır (`shift >= h`)**; böylece test dönemindeki (`t0+1 .. t0+h`) hiçbir gerçek gözlem öznitelik matrisine sızmaz.
  - Geleceğe dönük yalnızca bilinen takvim döngüleri (`dayofweek`, `month`, `dayofyear`, `is_weekend`, `sin/cos`) ve kapalı tatil bayrağı (`is_holiday_closed`) kullanılır.
  - Tüm model çıktıları fiziksel talep kısıtı gereği `0.0`'a kırpılır (`demand >= 0`).

## 2. Ürün × Ufuk Bazında En İyi Modeller (Pooled WAPE ve MASE)

| Ürün | Ufuk (Gün) | En İyi Model (WAPE) | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | En İyi Model (MASE) |
|---|---:|---|---:|---:|---:|---|
| `product_1` | 7 | **SARIMA_Weekly** | 24.50% | 26.46% | 0.736 | **SARIMA_Weekly** (0.736) |
| `product_1` | 14 | **RandomForest_Direct** | 24.83% | 24.98% | 0.773 | **RandomForest_Direct** (0.773) |
| `product_1` | 28 | **SARIMA_Weekly** | 23.83% | 23.96% | 0.742 | **SARIMA_Weekly** (0.742) |
| `product_2` | 7 | **RandomForest_Direct** | 26.74% | 27.20% | 0.784 | **RandomForest_Direct** (0.784) |
| `product_2` | 14 | **HoltWinters_Add7** | 26.63% | 27.13% | 0.780 | **HoltWinters_Add7** (0.780) |
| `product_2` | 28 | **XGBoost_Direct** | 27.21% | 28.61% | 0.802 | **XGBoost_Direct** (0.802) |
| `product_3` | 7 | **HoltWinters_Add7** | 27.13% | 30.13% | 0.689 | **HoltWinters_Add7** (0.689) |
| `product_3` | 14 | **HoltWinters_Add7** | 27.30% | 29.15% | 0.715 | **HoltWinters_Add7** (0.715) |
| `product_3` | 28 | **SARIMA_Weekly** | 28.42% | 30.06% | 0.742 | **SARIMA_Weekly** (0.742) |
| `product_5` | 7 | **SARIMA_Weekly** | 29.53% | 32.22% | 0.923 | **SARIMA_Weekly** (0.923) |
| `product_5` | 14 | **XGBoost_Direct** | 27.90% | 29.91% | 0.864 | **XGBoost_Direct** (0.864) |
| `product_5` | 28 | **RandomForest_Direct** | 28.31% | 30.01% | 0.887 | **RandomForest_Direct** (0.887) |
| `product_7` | 7 | **SARIMA_Weekly** | 18.87% | 19.78% | 0.918 | **SARIMA_Weekly** (0.918) |
| `product_7` | 14 | **SARIMA_Weekly** | 20.13% | 20.70% | 0.998 | **SARIMA_Weekly** (0.998) |
| `product_7` | 28 | **SARIMA_Weekly** | 20.33% | 20.64% | 1.024 | **SARIMA_Weekly** (1.024) |

## 3. Tüm Ürünler Ortalamasında Model Özeti ve Çalışma Süreleri

| Model | Ufuk 7g Ort. WAPE (%) | Ufuk 14g Ort. WAPE (%) | Ufuk 28g Ort. WAPE (%) | Ufuk 28g Ort. MASE | Ort. Çalışma Süresi (sn/fold) |
|---|---:|---:|---:|---:|---:|
| `Naive` | 39.82% | 40.09% | 40.28% | 1.333 | 0.0000 |
| `SeasonalNaive_7` | 33.41% | 33.66% | 35.03% | 1.151 | 0.0001 |
| `MovingAverage_7` | 32.92% | 33.82% | 34.42% | 1.135 | 0.0000 |
| `HoltWinters_Add7` | 25.70% | 25.89% | 26.91% | 0.882 | 0.1703 |
| `SARIMA_Weekly` | 25.69% | 25.69% | 26.67% | 0.871 | 1.8417 |
| `RandomForest_Direct` | 25.77% | 26.13% | 26.33% | 0.867 | 0.2199 |
| `XGBoost_Direct` | 25.99% | 25.84% | 26.00% | 0.852 | 0.1392 |

## 4. Detaylı Ürün × Ufuk Karşılaştırma Tabloları

### `product_1`

| Ufuk | Model | Pooled MAE | Pooled RMSE | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | Fold Ort. MASE | Süre (sn/fold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | `SARIMA_Weekly` | 373.68 | 510.52 | 24.50% | 26.46% | 0.736 | 0.740 | 1.8963 |
| 7 | `HoltWinters_Add7` | 374.60 | 495.37 | 24.56% | 26.14% | 0.738 | 0.742 | 0.1645 |
| 7 | `RandomForest_Direct` | 379.27 | 506.18 | 24.87% | 26.25% | 0.747 | 0.750 | 0.2233 |
| 7 | `XGBoost_Direct` | 385.13 | 509.21 | 25.25% | 26.82% | 0.758 | 0.762 | 0.1769 |
| 7 | `SeasonalNaive_7` | 533.81 | 692.50 | 35.00% | 36.16% | 1.051 | 1.057 | 0.0001 |
| 7 | `MovingAverage_7` | 556.87 | 671.87 | 36.51% | 38.39% | 1.097 | 1.103 | 0.0000 |
| 7 | `Naive` | 682.29 | 831.59 | 44.74% | 45.80% | 1.344 | 1.352 | 0.0000 |
| 14 | `RandomForest_Direct` | 392.45 | 557.97 | 24.83% | 24.98% | 0.773 | 0.778 | 0.2163 |
| 14 | `XGBoost_Direct` | 393.17 | 552.98 | 24.88% | 25.17% | 0.774 | 0.779 | 0.1610 |
| 14 | `SARIMA_Weekly` | 394.59 | 561.75 | 24.97% | 25.30% | 0.777 | 0.783 | 1.8963 |
| 14 | `HoltWinters_Add7` | 402.74 | 556.53 | 25.48% | 25.78% | 0.793 | 0.799 | 0.1645 |
| 14 | `SeasonalNaive_7` | 520.16 | 713.15 | 32.91% | 33.25% | 1.024 | 1.031 | 0.0001 |
| 14 | `MovingAverage_7` | 592.73 | 738.55 | 37.50% | 38.14% | 1.167 | 1.175 | 0.0000 |
| 14 | `Naive` | 694.25 | 854.13 | 43.92% | 44.21% | 1.367 | 1.377 | 0.0000 |
| 28 | `SARIMA_Weekly` | 376.78 | 526.48 | 23.83% | 23.96% | 0.742 | 0.748 | 1.8963 |
| 28 | `HoltWinters_Add7` | 383.52 | 528.29 | 24.26% | 24.25% | 0.755 | 0.761 | 0.1645 |
| 28 | `XGBoost_Direct` | 389.01 | 527.24 | 24.61% | 24.74% | 0.766 | 0.771 | 0.1557 |
| 28 | `RandomForest_Direct` | 391.11 | 529.09 | 24.74% | 24.84% | 0.770 | 0.775 | 0.2149 |
| 28 | `SeasonalNaive_7` | 519.65 | 691.04 | 32.87% | 32.82% | 1.023 | 1.030 | 0.0001 |
| 28 | `MovingAverage_7` | 586.19 | 725.42 | 37.08% | 37.33% | 1.155 | 1.162 | 0.0000 |
| 28 | `Naive` | 694.14 | 858.93 | 43.90% | 43.81% | 1.367 | 1.377 | 0.0000 |

### `product_2`

| Ufuk | Model | Pooled MAE | Pooled RMSE | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | Fold Ort. MASE | Süre (sn/fold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | `RandomForest_Direct` | 198.34 | 261.01 | 26.74% | 27.20% | 0.784 | 0.788 | 0.2113 |
| 7 | `HoltWinters_Add7` | 203.09 | 278.57 | 27.38% | 27.72% | 0.803 | 0.806 | 0.1633 |
| 7 | `XGBoost_Direct` | 203.50 | 266.08 | 27.44% | 27.99% | 0.805 | 0.809 | 0.1354 |
| 7 | `SARIMA_Weekly` | 206.49 | 282.22 | 27.84% | 28.48% | 0.816 | 0.820 | 1.6656 |
| 7 | `MovingAverage_7` | 253.35 | 362.81 | 34.16% | 35.07% | 1.002 | 1.006 | 0.0000 |
| 7 | `SeasonalNaive_7` | 259.63 | 359.24 | 35.01% | 36.08% | 1.026 | 1.032 | 0.0001 |
| 7 | `Naive` | 307.31 | 407.70 | 41.43% | 44.08% | 1.215 | 1.222 | 0.0000 |
| 14 | `HoltWinters_Add7` | 197.23 | 275.45 | 26.63% | 27.13% | 0.780 | 0.783 | 0.1633 |
| 14 | `XGBoost_Direct` | 197.49 | 264.99 | 26.67% | 27.69% | 0.781 | 0.785 | 0.1785 |
| 14 | `RandomForest_Direct` | 198.34 | 264.29 | 26.78% | 27.91% | 0.784 | 0.788 | 0.2162 |
| 14 | `SARIMA_Weekly` | 203.10 | 281.91 | 27.43% | 28.21% | 0.803 | 0.807 | 1.6656 |
| 14 | `MovingAverage_7` | 257.93 | 364.89 | 34.83% | 36.06% | 1.020 | 1.025 | 0.0000 |
| 14 | `SeasonalNaive_7` | 260.40 | 369.81 | 35.17% | 36.31% | 1.030 | 1.035 | 0.0001 |
| 14 | `Naive` | 298.48 | 406.65 | 40.31% | 42.96% | 1.180 | 1.188 | 0.0000 |
| 28 | `XGBoost_Direct` | 202.88 | 265.80 | 27.21% | 28.61% | 0.802 | 0.807 | 0.1362 |
| 28 | `RandomForest_Direct` | 209.07 | 269.44 | 28.04% | 29.55% | 0.827 | 0.831 | 0.2176 |
| 28 | `HoltWinters_Add7` | 224.45 | 302.25 | 30.10% | 31.03% | 0.887 | 0.892 | 0.1633 |
| 28 | `SARIMA_Weekly` | 230.46 | 307.46 | 30.91% | 32.03% | 0.911 | 0.916 | 1.6656 |
| 28 | `MovingAverage_7` | 272.22 | 373.00 | 36.51% | 37.63% | 1.076 | 1.082 | 0.0000 |
| 28 | `SeasonalNaive_7` | 289.77 | 403.72 | 38.86% | 40.47% | 1.146 | 1.152 | 0.0001 |
| 28 | `Naive` | 300.04 | 415.94 | 40.24% | 41.60% | 1.186 | 1.196 | 0.0000 |

### `product_3`

| Ufuk | Model | Pooled MAE | Pooled RMSE | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | Fold Ort. MASE | Süre (sn/fold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | `HoltWinters_Add7` | 155.87 | 201.93 | 27.13% | 30.13% | 0.689 | 0.707 | 0.1738 |
| 7 | `RandomForest_Direct` | 157.33 | 209.37 | 27.38% | 30.96% | 0.696 | 0.714 | 0.2209 |
| 7 | `SARIMA_Weekly` | 159.18 | 207.81 | 27.70% | 30.81% | 0.704 | 0.722 | 1.7592 |
| 7 | `XGBoost_Direct` | 159.25 | 205.40 | 27.72% | 30.39% | 0.704 | 0.723 | 0.1237 |
| 7 | `MovingAverage_7` | 182.33 | 240.79 | 31.73% | 34.70% | 0.806 | 0.828 | 0.0000 |
| 7 | `SeasonalNaive_7` | 204.56 | 257.21 | 35.60% | 38.73% | 0.905 | 0.928 | 0.0001 |
| 7 | `Naive` | 227.34 | 293.95 | 39.57% | 42.67% | 1.005 | 1.033 | 0.0000 |
| 14 | `HoltWinters_Add7` | 161.62 | 208.24 | 27.30% | 29.15% | 0.715 | 0.734 | 0.1738 |
| 14 | `SARIMA_Weekly` | 162.93 | 211.56 | 27.52% | 29.51% | 0.721 | 0.740 | 1.7592 |
| 14 | `XGBoost_Direct` | 167.18 | 211.30 | 28.24% | 29.79% | 0.739 | 0.759 | 0.1436 |
| 14 | `RandomForest_Direct` | 170.08 | 214.43 | 28.73% | 30.66% | 0.752 | 0.772 | 0.2293 |
| 14 | `MovingAverage_7` | 197.43 | 252.60 | 33.35% | 35.58% | 0.873 | 0.897 | 0.0000 |
| 14 | `SeasonalNaive_7` | 209.51 | 263.64 | 35.39% | 37.61% | 0.926 | 0.951 | 0.0001 |
| 14 | `Naive` | 243.77 | 316.18 | 41.17% | 43.55% | 1.078 | 1.107 | 0.0000 |
| 28 | `SARIMA_Weekly` | 167.73 | 221.95 | 28.42% | 30.06% | 0.742 | 0.762 | 1.7592 |
| 28 | `HoltWinters_Add7` | 167.75 | 220.63 | 28.42% | 29.87% | 0.742 | 0.762 | 0.1738 |
| 28 | `RandomForest_Direct` | 169.74 | 217.35 | 28.76% | 29.76% | 0.751 | 0.771 | 0.2285 |
| 28 | `XGBoost_Direct` | 170.72 | 216.91 | 28.92% | 30.15% | 0.755 | 0.775 | 0.1517 |
| 28 | `MovingAverage_7` | 200.12 | 258.30 | 33.90% | 35.84% | 0.885 | 0.909 | 0.0000 |
| 28 | `SeasonalNaive_7` | 215.46 | 272.65 | 36.50% | 37.78% | 0.953 | 0.978 | 0.0001 |
| 28 | `Naive` | 246.17 | 323.66 | 41.70% | 43.49% | 1.089 | 1.119 | 0.0000 |

### `product_5`

| Ufuk | Model | Pooled MAE | Pooled RMSE | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | Fold Ort. MASE | Süre (sn/fold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | `SARIMA_Weekly` | 154.94 | 213.54 | 29.53% | 32.22% | 0.923 | 0.903 | 1.8621 |
| 7 | `XGBoost_Direct` | 156.41 | 217.69 | 29.81% | 31.27% | 0.932 | 0.911 | 0.1306 |
| 7 | `RandomForest_Direct` | 157.38 | 220.83 | 29.99% | 31.54% | 0.938 | 0.917 | 0.2163 |
| 7 | `HoltWinters_Add7` | 158.05 | 214.98 | 30.12% | 32.44% | 0.942 | 0.921 | 0.1823 |
| 7 | `SeasonalNaive_7` | 188.84 | 259.05 | 35.99% | 39.35% | 1.125 | 1.101 | 0.0001 |
| 7 | `MovingAverage_7` | 190.49 | 251.83 | 36.30% | 39.10% | 1.135 | 1.109 | 0.0000 |
| 7 | `Naive` | 210.59 | 290.01 | 40.13% | 43.02% | 1.255 | 1.232 | 0.0000 |
| 14 | `XGBoost_Direct` | 144.97 | 192.03 | 27.90% | 29.91% | 0.864 | 0.846 | 0.1148 |
| 14 | `SARIMA_Weekly` | 147.54 | 196.13 | 28.40% | 31.52% | 0.879 | 0.861 | 1.8621 |
| 14 | `RandomForest_Direct` | 148.38 | 197.42 | 28.56% | 30.64% | 0.884 | 0.866 | 0.2206 |
| 14 | `HoltWinters_Add7` | 151.20 | 197.59 | 29.10% | 32.19% | 0.901 | 0.882 | 0.1823 |
| 14 | `MovingAverage_7` | 185.44 | 240.19 | 35.69% | 39.18% | 1.105 | 1.082 | 0.0000 |
| 14 | `SeasonalNaive_7` | 192.43 | 252.25 | 37.04% | 40.97% | 1.147 | 1.123 | 0.0001 |
| 14 | `Naive` | 210.90 | 277.65 | 40.59% | 44.40% | 1.257 | 1.236 | 0.0000 |
| 28 | `RandomForest_Direct` | 148.89 | 206.49 | 28.31% | 30.01% | 0.887 | 0.871 | 0.2214 |
| 28 | `XGBoost_Direct` | 149.57 | 207.64 | 28.44% | 30.11% | 0.891 | 0.875 | 0.1159 |
| 28 | `SARIMA_Weekly` | 157.20 | 218.04 | 29.89% | 32.62% | 0.937 | 0.918 | 1.8621 |
| 28 | `HoltWinters_Add7` | 160.01 | 217.61 | 30.42% | 32.97% | 0.954 | 0.935 | 0.1823 |
| 28 | `MovingAverage_7` | 191.75 | 255.52 | 36.46% | 39.23% | 1.143 | 1.120 | 0.0000 |
| 28 | `SeasonalNaive_7` | 203.41 | 271.74 | 38.67% | 42.24% | 1.212 | 1.188 | 0.0001 |
| 28 | `Naive` | 216.85 | 295.78 | 41.23% | 44.16% | 1.292 | 1.273 | 0.0000 |

### `product_7`

| Ufuk | Model | Pooled MAE | Pooled RMSE | Pooled WAPE (%) | Fold Ort. WAPE (%) | Pooled MASE | Fold Ort. MASE | Süre (sn/fold) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 7 | `SARIMA_Weekly` | 204.75 | 265.34 | 18.87% | 19.78% | 0.918 | 0.873 | 2.0251 |
| 7 | `HoltWinters_Add7` | 209.40 | 263.35 | 19.30% | 20.24% | 0.939 | 0.892 | 0.1677 |
| 7 | `XGBoost_Direct` | 214.32 | 275.32 | 19.75% | 20.59% | 0.961 | 0.914 | 0.1247 |
| 7 | `RandomForest_Direct` | 215.52 | 276.30 | 19.87% | 20.57% | 0.967 | 0.918 | 0.2115 |
| 7 | `SeasonalNaive_7` | 276.13 | 351.44 | 25.45% | 26.02% | 1.239 | 1.177 | 0.0001 |
| 7 | `MovingAverage_7` | 280.75 | 356.46 | 25.88% | 27.28% | 1.259 | 1.197 | 0.0000 |
| 7 | `Naive` | 360.73 | 455.12 | 33.25% | 34.84% | 1.618 | 1.540 | 0.0000 |
| 14 | `SARIMA_Weekly` | 222.42 | 285.61 | 20.13% | 20.70% | 0.998 | 0.950 | 2.0251 |
| 14 | `HoltWinters_Add7` | 231.16 | 289.35 | 20.92% | 21.56% | 1.037 | 0.987 | 0.1677 |
| 14 | `XGBoost_Direct` | 237.50 | 295.50 | 21.49% | 21.97% | 1.065 | 1.013 | 0.1354 |
| 14 | `RandomForest_Direct` | 240.49 | 296.68 | 21.76% | 22.23% | 1.079 | 1.027 | 0.2311 |
| 14 | `MovingAverage_7` | 306.23 | 384.35 | 27.71% | 28.51% | 1.374 | 1.309 | 0.0000 |
| 14 | `SeasonalNaive_7` | 307.25 | 391.59 | 27.80% | 28.38% | 1.378 | 1.312 | 0.0001 |
| 14 | `Naive` | 380.64 | 479.83 | 34.45% | 35.65% | 1.707 | 1.628 | 0.0000 |
| 28 | `SARIMA_Weekly` | 228.21 | 303.31 | 20.33% | 20.64% | 1.024 | 0.975 | 2.0251 |
| 28 | `XGBoost_Direct` | 233.54 | 316.24 | 20.80% | 20.97% | 1.048 | 0.996 | 0.1038 |
| 28 | `HoltWinters_Add7` | 239.43 | 308.40 | 21.33% | 21.72% | 1.074 | 1.023 | 0.1677 |
| 28 | `RandomForest_Direct` | 245.08 | 326.74 | 21.83% | 21.98% | 1.099 | 1.046 | 0.2188 |
| 28 | `MovingAverage_7` | 316.31 | 399.83 | 28.18% | 28.54% | 1.419 | 1.350 | 0.0000 |
| 28 | `SeasonalNaive_7` | 317.21 | 406.60 | 28.26% | 28.69% | 1.423 | 1.356 | 0.0001 |
| 28 | `Naive` | 385.48 | 485.85 | 34.34% | 35.31% | 1.729 | 1.649 | 0.0000 |

## 5. Üretilen Çıktı Dosyaları
- **Detaylı Metrikler (CSV):** `/home/emre/Desktop/talep_tahmini_sistemi/data/processed/benchmark_results.csv`
- **Fold Bazlı Tahminler (Parquet):** `/home/emre/Desktop/talep_tahmini_sistemi/data/processed/benchmark_predictions.parquet`
- **WAPE Karşılaştırma Grafiği:** `/home/emre/Desktop/talep_tahmini_sistemi/reports/figures/wape_model_karsilastirma.png`
- **Örnek 28 Günlük Backtest Grafiği:** `/home/emre/Desktop/talep_tahmini_sistemi/reports/figures/ornek_28gun_backtest.png`
