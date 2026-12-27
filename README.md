# Talep Tahmini ve Analitik Arayüz Sistemi

2020–2022 günlük perakende süt ürünleri satış verileri üzerinde **veri sızıntısız (leakage-free)** zaman serisi talep tahmini, 12-fold kronolojik walk-forward doğrulama, ezberleme (overfitting) denetimi ve **tek linkte çift modlu** (Son Kullanıcı & Uzman Analitik) Streamlit karar destek arayüzü sunan modüler tahmin sistemi.

---

## Veri Seti Kaynağı ve Akademik Atıf
- **Veri Seti:** Dairy Supply Chain Sales Dataset (MEVGAL, 2020–2022), Zenodo: https://zenodo.org/records/7853252
- **İlgili Makale:** I. Siniosoglou et al., *"Evaluating the Effect of Volatile Federated Timeseries on Modern DNNs: Attention over Long/Short Memory,"* IEEE MOCAST 2023.

---

## Veri Kalitesi Bulguları ve Temizleme Kuralları
Ham veri setindeki 7 ürün klasörü (21 `.xlsx` dosyası) üzerinde yapılan çapraz doğrulamada **5 temiz ürün** (`product_1`, `product_2`, `product_3`, `product_5`, `product_7`) standartlaştırılarak 1.096 günlük kesintisiz takvim ızgarasına (`5 × 1.096 = 5.480` satır) oturtulmuştur.

İki ürün matematiksel kanıtlarla modelleme kapsamı dışında bırakılmıştır:
- **`product 4` (Hariç Tutuldu):** 2022 dosyası 5 Ekim 2022 kesimli çift yıl dışa aktarımıdır; 1 Ocak–5 Ekim arası `previous_year` değerleri 277/277 günde (%100,00) `2020 + 2021` toplamına eşittir, 6 Ekim–31 Aralık arası ise 85/85 günde (%100,00) doğrudan 2021 kopyasıdır.
- **`product 6` (Hariç Tutuldu):** 2020 verisi `product 7` ile 362/362 günde (%100,00) birebir aynıdır; 2021 dosyası 361/361 günde (%100,00) `product 6 2020 + product 7 2021` toplamından oluşan çift sayımdır ve geçersiz `29 February 2021` satırı içerir. Tekilleştirme kararıyla tutarlı seri olan `product 7` tutulmuştur.

---

## Güncel Model Karşılaştırması (Düzenlileştirilmiş Modeller • 12-Fold Walk-Forward)
Başlangıç eğitimi `2020-01-01 – 2021-12-31` (731 gün), test dönemi `2022` üzerinde 28 günlük adımlarla 12 fold Expanding Window doğrulaması ile 5 ürün ortalaması:

| Model | 7 Gün Ort. WAPE (%) | 14 Gün Ort. WAPE (%) | 28 Gün Ort. WAPE (%) | 28 Gün Ort. MASE | Ort. Süre (sn/fold) |
|---|---:|---:|---:|---:|---:|
| `Naive` | 39,82% | 40,09% | 40,28% | 1,333 | 0,0000 |
| `SeasonalNaive_7` | 33,41% | 33,66% | 35,03% | 1,151 | 0,0001 |
| `MovingAverage_7` | 32,92% | 33,82% | 34,42% | 1,135 | 0,0000 |
| `HoltWinters_Add7` | 25,70% | 25,89% | 26,91% | 0,882 | 0,1703 |
| **`SARIMA_Weekly`** | **25,69%** | **25,69%** | 26,67% | 0,871 | 1,8417 |
| `RandomForest_Direct` *(Düzenli)* | 25,77% | 26,13% | 26,33% | 0,867 | 0,2199 |
| **`XGBoost_Direct`** *(Düzenli)* | 25,99% | 25,84% | **26,00%** | **0,852** | **0,1392** |

---

## Ezberleme (Overfitting) ve Genelleme Denetimi Özeti
- **İstatistiksel Modeller (`HoltWinters_Add7`, `SARIMA_Weekly`):** Train vs. Test WAPE oranı **1,06x – 1,10x** (Gap: `+1,60` – `+2,52` puan) olup ezberleme yoktur.
- **Ağaç Tabanlı ML Modelleri (`RandomForest_Direct`, `XGBoost_Direct`):** Düzenlileştirme öncesi 2,14x–3,31x olan Test/Train oranı, kalıcı düzenlileştirme (`RandomForest`: `max_depth=5, min_samples_leaf=10, max_features=0.7`; `XGBoost`: `max_depth=3, lr=0.03, min_child_weight=10, reg_lambda=5.0, reg_alpha=1.0`) ile **1,23x – 1,30x** bandına çekilmiş ve tüm ufuklarda Test WAPE iyileşmiştir.

---

## Proje Mimarisi
```text
talep_tahmini_sistemi/
├── .streamlit/config.toml        # Tema #3 (Zümrüt & Antrasit Koyu)
├── streamlit_app.py              # Tek linkte çift modlu ana giriş (Streamlit Cloud)
├── app.py                        # Bağımsız Uzman Analitik Arayüzü (5 sekme)
├── user_app.py                   # Bağımsız Son Kullanıcı Karar Destek Arayüzü
├── src/
│   ├── data/                     # ingestion.py, cleaning.py, validation.py
│   ├── features/                 # engineering.py (shift >= horizon sızıntısız öznitelikler)
│   ├── models/                   # baselines.py, statistical.py, ml_models.py
│   ├── evaluation/               # metrics.py, walk_forward.py
│   └── services/                 # forecast_service.py (senaryo bandı + güvenilirlik)
├── scripts/                      # build_dataset.py, run_benchmarks.py, audit_overfitting.py
├── data/processed/               # Temiz veri seti ve benchmark çıktıları
├── reports/                      # Aşama 3–6 raporları ve grafikler
└── tests/                        # 31 pytest birim, sızıntı ve bütünlük testi
```

---

## Yerel Çalıştırma ve Test Komutları

### Kurulum
```bash
pip install -r requirements.txt
```

### Tek Linkte Çift Modlu Uygulamayı Çalıştırma (Önerilen / Streamlit Cloud Ana Girişi)
```bash
streamlit run streamlit_app.py
```

### Ayrı Arayüzleri Çalıştırma
```bash
streamlit run app.py --server.port 8501       # Uzman Analitik Arayüzü
streamlit run user_app.py --server.port 8502  # Son Kullanıcı Karar Destek Arayüzü
```

### Otomatik Test Paketini Çalıştırma (`31/31 PASSED`)
```bash
pytest -v tests/
```
