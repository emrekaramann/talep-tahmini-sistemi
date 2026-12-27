# Talep Tahmini ve Analitik Arayüz Sistemi — Proje İlerleme ve Yönetici Özeti

## 1. Projenin Amacı ve Sistem Mimarisi
Bu proje, 2020–2022 dönemine ait günlük perakende satış verilerinden (`.xlsx`) yola çıkarak veri sızıntısız, istatistiksel olarak doğrulanmış ve iki farklı kullanıcı profiline hitap eden uçtan uca bir **Talep Tahmini ve Karar Destek Sistemi** geliştirmeyi amaçlamaktadır.

Sistem, modüler bir boru hattı mimarisiyle tasarlanmıştır:

```text
Ham Veri (Salt-Okunur .xlsx)
  → Veri Okuma, Temizleme ve Otomatik Doğrulama (src/data/)
  → Sızıntısız Öznitelik Mühendisliği & 7 Tahmin Modeli (src/features/, src/models/)
  → 12-Fold Expanding Window Walk-Forward Değerlendirme (src/evaluation/)
  → Merkezi Tahmin Servisi (src/services/forecast_service.py)
  → Uzman Analitik Arayüzü (app.py) & Son Kullanıcı Karar Destek Arayüzü (user_app.py)
```

---

## 2. Veri Kalitesi Bulguları ve Kapsam Kararı
Ham veri setindeki 7 ürün klasörü (21 Excel dosyası) üzerinde yürütülen çapraz doğrulama sonucunda, **5 temiz ürün** (`product_1`, `product_2`, `product_3`, `product_5`, `product_7`) standartlaştırılarak 1.096 günlük kesintisiz takvim ızgarasına (`5 × 1.096 = 5.480` satır) oturtulmuştur (`product_1/2` 2020 sütun kaymaları, `product_2` 2022 sütun adı farkı, `product_5` 2022 87 eksik yıl ve 367. özet satırı, `Infinity`/`∞` metinleri temizlenmiştir).

İki ürün, aşağıdaki **matematiksel kanıtlar** nedeniyle modelleme kapsamı dışında bırakılmıştır:
- **`product 4` (Hariç Tutuldu):** 2022 dosyası BI sisteminden 5 Ekim 2022'de çift yıl filtresiyle dışa aktarılmıştır. 1 Ocak–5 Ekim arası `previous_year_daily_unit_sales_kg` değerleri **277/277 günde (%100,00; `max_diff = 0,0000`)** `2020 + 2021` toplamına eşittir (`2022` satışı ise `2021 + 2022` çift sayımıdır). 6 Ekim–31 Aralık arası ise **85/85 günde (%100,00)** doğrudan 2021 verisinin kopyasıdır.
- **`product 6` (Hariç Tutuldu):** `product 6` ve `product 7` bağımsız ürünler değildir. 2020 verileri `kg`, `returns` ve `POD` bazında **362/362 günde (%100,00)** birebir aynıdır; `product 6 2021` dosyası **361/361 günde (%100,00; `max_diff = 0,0000`)** `product 6 2020 + product 7 2021` toplamından oluşan çift sayımdır ve bu birleştirme nedeniyle geçersiz **`29 February 2021`** satırını içermektedir. Tekilleştirme kararıyla tutarlı seri olan `product 7` tutulmuş, `product 6` çıkarılmıştır.

Birim ağırlık tutarlılığı nedeniyle birincil hedef değişken olarak **`daily_unit_sales_kg` (`demand_kg`)** seçilmiş, eksik tatil günleri ve negatif net satış günleri açık bayraklarla (`is_holiday_closed`, `was_negative_net_sales`) `0.0` tabanına standardize edilmiştir.

---

## 3. 12-Fold Walk-Forward Doğrulama ve Model Karşılaştırması
Rastgele bölme yapılmaksızın, **2020–2021 başlangıç eğitimi (731 gün)** ardından **2022 yılı üzerinde 28 günlük adımlarla 12 fold** Expanding Window Walk-Forward doğrulaması uygulanmıştır. ML modellerinde (`RandomForest_Direct`, `XGBoost_Direct`) her ufuk (`h = 7, 14, 28`) için tüm hedef ve dışsal lag/rolling öznitelikleri `shift >= h` kuralıyla üretilerek geleceğe dönük veri sızıntısı tamamen engellenmiştir.

| Model | 7 Gün Ort. WAPE (%) | 14 Gün Ort. WAPE (%) | 28 Gün Ort. WAPE (%) | 28 Gün Ort. MASE | Ort. Süre (sn/fold) |
|---|---:|---:|---:|---:|---:|
| `Naive` | 39,82% | 40,09% | 40,28% | 1,333 | 0,0000 |
| `SeasonalNaive_7` | 33,41% | 33,66% | 35,03% | 1,151 | 0,0001 |
| `MovingAverage_7` | 32,92% | 33,82% | 34,42% | 1,135 | 0,0000 |
| `HoltWinters_Add7` | 25,70% | 25,89% | 26,91% | 0,882 | 0,1691 |
| **`SARIMA_Weekly`** | **25,69%** | **25,69%** | 26,67% | 0,871 | 1,8703 |
| `RandomForest_Direct` | 26,12% | 26,37% | 26,51% | 0,872 | 0,2975 |
| **`XGBoost_Direct`** | 26,74% | 26,75% | **26,39%** | **0,865** | 0,4007 |

- **Özet Bulgu:** Gelişmiş istatistiksel ve ML modelleri, temel (baseline) modellere kıyasla ortalama **7–14 puan WAPE iyileşmesi** sağlamaktadır. Kısa ve orta vadede (`7–14 gün`) **`SARIMA_Weekly`** ve **`HoltWinters_Add7`** öne çıkarken, uzun vadede (`28 gün`) **`XGBoost_Direct`** (`%26,39` WAPE, `0,865` MASE) en yüksek genel doğruluğa ulaşmıştır.

---

## 4. Test Doğrulaması ve Arayüz Yetenekleri
- **Otomatik Test Durumu:** Veri boru hattı (10 test), veri sızıntısı ve modelleme (8 test) ile tahmin servisi ve arayüz derleme doğrulaması (13 test) dahil toplam **31/31 `pytest` testi başarıyla geçmektedir**.
- **Uzman Analitik Arayüzü (`app.py` — 5 Sekme):** Genel Bakış KPI'ları, Veri Kalitesi & EDA grafikleri, 7 modelin metrik/hız karşılaştırması ve ML Özellik Önemi (Feature Importance) grafiği, 12-fold Backtest İnceleyici ve otomatik/manuel model seçimiyle 2023 ileriye dönük tahmin + CSV/Markdown dışa aktarma.
- **Son Kullanıcı Karar Destek Arayüzü (`user_app.py`):** Teknik jargon içermeyen; ürün, tahmin süresi (`7/14/28 gün`) ve birim (`kg` / `Tahmini Adet`) seçimiyle beklenen toplam talep, en yoğun gün, önceki döneme göre değişim, ölçülebilir güvenilirlik rozeti (`Yüksek`/`Orta`/`Düşük`), ampirik %10–%90 artık tabanlı Temkinli–Yüksek senaryo bandı ve tek tıkla CSV/Markdown rapor indirme özellikleri sunar.

---

## 5. Veri Seti Kaynağı ve Akademik Atıf
- **Veri Seti:** Dairy Supply Chain Sales Dataset (MEVGAL, 2020–2022), Zenodo: https://zenodo.org/records/7853252
- **İlgili Makale:** I. Siniosoglou et al., *"Evaluating the Effect of Volatile Federated Timeseries on Modern DNNs: Attention over Long/Short Memory,"* IEEE MOCAST 2023.
