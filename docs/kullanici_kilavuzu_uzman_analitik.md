# Uzman Analitik Arayüzü Kullanıcı Kılavuzu

**Sistem Adı:** Talep Tahmini ve Analitik Arayüz Sistemi  
**Hedef Kitle:** Veri bilimciler, talep analistleri, akademik değerlendiriciler ve teknik kullanıcılar

---

## 1. Sisteme Giriş ve Uzman Analitik Moduna Geçiş

Uygulamayı yerel ortamda başlatmak için proje kök dizininde aşağıdaki komutu çalıştırın:

```bash
streamlit run streamlit_app.py
```

*(İsteğe bağlı olarak yalnızca uzman ekranını bağımsız başlatmak için `streamlit run app.py` komutu da kullanılabilir.)*

Uygulama açıldığında sol menüdeki **Arayüz Modu** seçicisinden **Uzman Analitik Modu**'nu işaretleyin. Bu mod, üstte yer alan **5 sekme** üzerinden uçtan uca veri kalitesi, model kıyaslama, backtest ve ileriye dönük tahmin araçlarını sunar.

---

## 2. Sol Menü ve 5 Sekmenin Detaylı Kullanımı

### 2.1. Sekme 1: Genel Bakış

Sistemdeki 5 temiz ürünün (`product_1`, `product_2`, `product_3`, `product_5`, `product_7`) 2020–2022 dönemindeki genel talep hacmini ve 28 günlük en iyi model performansını özetler.

![Uzman Analitik Modu — Sekme 1: Genel Bakış](screenshots/06_uzman_sekme1_genel_bakis.png)

- **Üretilen Çıktılar:**
  - **4 Üst KPI Kartı:** Aktif temiz ürün sayısı (5), toplam 3 yıllık talep (kg), günlük ortalama toplam talep (kg) ve 28 günlük ufukta en iyi modellerin ortalama WAPE (%) değeri.
  - **Ürün Bazlı KPI Tablosu:** Gün sayısı (`1.096`), toplam/ortalama/medyan/maksimum talep, kapalı tatil günü, kırpılan negatif gün sayısı ve birim ağırlık (`unit_weight_kg`).
  - **Aylık Talep Trendi Grafiği:** 5 ürünün 2020–2022 aylık toplam satış seyri (interaktif yakınlaştırma ve seri açma/kapama destekli).
  - **Ürün × Ufuk En İyi Model Özeti:** Her ürün ve `7 / 14 / 28` gün ufku için Pooled WAPE, Fold Ort. WAPE, Pooled MASE ve Fold Ort. MASE değerleri.

---

### 2.2. Sekme 2: Veri Kalitesi ve EDA

Ham veri setinden modellemeye hazır 5.480 satırlık temiz veri setine geçişte uygulanan doğrulama kararlarını ve mevsimsellik profillerini sunar.

![Uzman Analitik Modu — Sekme 2: Veri Kalitesi ve EDA](screenshots/07_uzman_sekme2_veri_kalitesi.png)

- **İçerik ve Çıktılar:**
  - **Kapsam Dışı Ürünler Tablosu:** `product 4` (5 Ekim 2022 kesimli çift yıl toplamı ve Q4 2021 kopyası) ile `product 6` (`product 7` ile 2020'de %100 aynı, 2021'de `2020+2021` çift sayımı ve geçersiz `29 February 2021` satırı) ürünlerinin neden modelleme dışı bırakıldığı belgelenir.
  - **Haftanın Günü Mevsimselliği Grafiği:** Pazartesi–Pazar ortalama günlük satış profili (hafta içi / hafta sonu ayrımı).
  - **Aylık Mevsimsellik Profili Grafiği:** Ocak–Aralık 3 yıllık ortalama talep döngüsü.
  - **Resmî Veri Kaynağı Bilgisi:** Dairy Supply Chain Sales Dataset (MEVGAL, 2020–2022, Zenodo) ve IEEE MOCAST 2023 akademik atfı.

---

### 2.3. Sekme 3: Model Karşılaştırması ve Overfitting Özeti

7 farklı tahmin modelinin (`Naive`, `SeasonalNaive_7`, `MovingAverage_7`, `HoltWinters_Add7`, `SARIMA_Weekly`, `RandomForest_Direct`, `XGBoost_Direct`) 12-fold Expanding Window Walk-Forward doğrulama sonuçlarını kıyaslar.

![Uzman Analitik Modu — Sekme 3: Model Karşılaştırması](screenshots/08_uzman_sekme3_model_karsilastirma.png)

- **Kontroller ve Filtreler:**
  - **Tahmin Ufku (Gün):** `7`, `14` veya `28` gün seçilerek grafik ve tablo güncellenir.
  - **Ürün Filtresi:** Bir veya birden fazla ürünü aynı anda karşılaştırmak için çoklu seçim kutusu.
  - **Özellik Önemi (Feature Importance) Seçicileri:** Seçili ürün ve ML modeli (`XGBoost_Direct` veya `RandomForest_Direct`) için en etkili ilk 10 özniteliği yatay çubuk grafikte gösterir.
- **Üretilen Çıktılar:**
  - **Pooled WAPE (%) Karşılaştırma Çubuk Grafiği** (düşük değer daha yüksek doğruluk anlamına gelir).
  - **Detaylı Metrik Tablosu:** `Pooled WAPE (%)`, `Fold Ort. WAPE (%)`, `Pooled MASE`, `Fold Ort. MASE`, `Pooled MAE (kg)`, `Pooled RMSE (kg)` ve `Ort. Süre (sn/fold)`.
  - **Aşırı Uyum (Overfitting) ve Genelleme Özeti Kutusu + Açılır Grafik (`st.expander`):** İstatistiksel modellerin (`1,06x–1,10x`) ve düzenlileştirilmiş ML modellerinin (`1,23x–1,30x`) 12-fold Train vs. Test karşılaştırmasını özetler; açılır panelde `train_vs_test_wape.png` grafiği görüntülenir.

---

### 2.4. Sekme 4: Backtest İnceleyici

2022 yılı üzerindeki 12 walk-forward test penceresinden herhangi birini seçerek modellerin gerçek satışlara ne kadar yaklaştığını gün bazında incelemenizi sağlar.

![Uzman Analitik Modu — Sekme 4: Backtest İnceleyici](screenshots/09_uzman_sekme4_backtest.png)

- **Kontroller ve Adım Adım Kullanım:**
  1. **Ürün** açılır listesinden incelemek istediğiniz ürünü seçin.
  2. **Ufuk (Gün)** olarak `7`, `14` veya `28` gün belirleyin.
  3. **Fold (2022)** seçicisinden `1` ile `12` arasında ilgili 28 günlük test dönemini seçin.
  4. **Karşılaştırılacak Modeller** çoklu seçicisiyle en iyi modeli, diğer istatistiksel/ML modellerini ve `SeasonalNaive_7` referansını aynı grafikte üst üste bindirin.
- **Üretilen Çıktı:** Koyu arka planda yüksek kontrastlı beyaz (`#FFFFFF`) **Gerçek Talep** çizgisi ile seçilen modellerin tahmin eğrilerini gösteren interaktif çizgi grafik.

---

### 2.5. Sekme 5: Gelecek Tahmini ve Raporlama

Tüm temiz veri (`2020-01-01` – `2022-12-31`) üzerinde seçilen modeli eğiterek `2023-01-01` başlangıçlı ileriye dönük tahmin, ampirik senaryo bandı ve indirilebilir teknik rapor üretir.

![Uzman Analitik Modu — Sekme 5: Gelecek Tahmini ve Raporlama](screenshots/10_uzman_sekme5_gelecek_tahmini.png)

- **Kontroller ve Adım Adım Kullanım:**
  1. **Ürün** ve **Tahmin Ufku (Gün)** (`7`, `14`, `28`) seçin.
  2. **Gösterim Birimi** olarak `Kilogram (kg)` veya `Tahmini Adet` seçin.
  3. **Model Seçimi** kutusundan `Otomatik En İyi` (benchmark Pooled WAPE kazananı) veya 7 modelden herhangi birini **manuel** olarak seçin.
  4. Üstteki 4 KPI kartını inceleyin: **Kullanılan Model**, **Beklenen Toplam**, **En Yoğun Gün** ve **Geçmiş Doğruluk** (`WAPE % • Fold MASE` alt bilgisiyle).
  5. Grafiği ve `YYYY-MM-DD` biçimli günlük senaryo tablosunu kontrol edin.
  6. Alt bölümdeki **CSV Tablosunu İndir** veya **Markdown Raporunu İndir** butonlarıyla teknik metrikleri (model adı, WAPE, Fold MASE, ampirik `q10`/`q90` artıkları) içeren çıktıları dışa aktarın.

---

## 3. Olası Hata, Uyarı ve Kısıt Mesajları Rehberi

| Mesaj / Durum | Anlamı | Çözüm Adımı |
|---|---|---|
| **En az bir model seçiniz.** *(Sekme 4)* | Backtest İnceleyici'deki çoklu model filtresi tamamen boş bırakılmıştır. | **Karşılaştırılacak Modeller** alanından en az bir model seçin. |
| **Geçersiz Tahmin Seçimi** *(Pop-up / Uyarı)* | Geçersiz ürün kodu, desteklenmeyen ufuk veya tanımlı olmayan bir model adı ile servis çağrısı yapılmıştır. | Yalnızca 5 temiz ürün, `7 / 14 / 28` gün ufuk ve listedeki 7 geçerli modelden birini seçin. |
| **Genelleme grafiği bulunamadı.** *(Sekme 3 Expander)* | `reports/figures/train_vs_test_wape.png` dosyası çalışma dizininde eksiktir. | `python3 scripts/audit_overfitting.py` scriptini çalıştırarak grafiği yeniden üretin. |
| **Birim Dönüşüm Notu (`0,22 kg/adet` vb.)** *(Sekme 5)* | `Tahmini Adet` seçildiğinde sonuçların `demand_kg / unit_weight_kg` ile hesaplandığını hatırlatan bilgilendirmedir. | Hata değildir; kilogram bazlı ham değerler için `Kilogram (kg)` seçeneğine geçebilirsiniz. |
| **İşlem sırasında beklenmeyen bir sorun oluştu.** | Beklenmeyen bir çalışma zamanı veya bellek hatası yakalanmış, teknik traceback gizlenmiştir. | Seçimlerinizi kontrol edip tekrar deneyin; gerekirse tarayıcı sayfasını yenileyin. |
