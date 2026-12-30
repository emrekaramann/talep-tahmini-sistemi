# Son Kullanıcı ve CSV Yükleme Arayüzü Kullanıcı Kılavuzu

**Sistem Adı:** Talep Tahmini ve Analitik Arayüz Sistemi  
**Hedef Kitle:** Sipariş, stok ve talep planlama ekipleri (teknik ön bilgi gerektirmez)

---

## 1. Sisteme Giriş ve Arayüz Modu Seçimi

Uygulamaya kurum içi canlı web bağlantısı üzerinden veya yerel ortamda aşağıdaki komutla erişebilirsiniz:

```bash
streamlit run streamlit_app.py
```

Uygulama açıldığında ekranın sol tarafındaki **Arayüz Modu** menüsünden ihtiyacınıza uygun görünümü seçebilirsiniz:

- **Son Kullanıcı Modu (Varsayılan):** Hazır perakende veri setindeki 5 temiz ürün için tek ekranda hızlı talep öngörüsü ve planlama çıktıları sunar.
- **Uzman Analitik Modu:** Veri bilimciler ve analistler için 5 sekmeli teknik inceleme ve model kıyaslama ekranıdır (ayrı kılavuzda anlatılmıştır).
- **Kendi Verini Yükle (CSV):** Kendi bilgisayarınızdaki günlük satış `.csv` dosyasını yükleyerek bağımsız talep tahmini almanızı sağlar.

---

## 2. Son Kullanıcı Modu

Son Kullanıcı Modu, teknik terimler olmadan doğrudan sipariş ve stok kararlarını destekleyecek biçimde tasarlanmıştır.

![Son Kullanıcı Modu Genel Görünüm](screenshots/01_son_kullanici_genel.png)

### 2.1. Sol Menü Kontrolleri ve Ne İşe Yaradıkları

| Kontrol | Açıklama | Seçenekler |
|---|---|---|
| **Ürün Seçin** | Tahmin üretilecek ürünü belirler. | `Ürün 1 (product_1)`, `Ürün 2 (product_2)`, `Ürün 3 (product_3)`, `Ürün 5 (product_5)`, `Ürün 7 (product_7)` |
| **Tahmin Süresi** | Geleceğe dönük kaç günlük talep öngörüsü yapılacağını seçer. | `7 Gün`, `14 Gün`, `28 Gün` |
| **Gösterim Birimi** | Tüm kart, grafik ve tabloların hangi ölçü birimiyle gösterileceğini belirler. | `Kilogram (kg)` veya `Tahmini Adet` |

> **Birim Dönüşüm Notu:** `Tahmini Adet` seçildiğinde her ürün kendi standart birim ağırlığına göre (`product_1/3/5`: `0,60 kg`, `product_2`: `1,00 kg`, `product_7`: `0,22 kg`) otomatik dönüştürülür ve ekranın üstünde kısa bir bilgi notu gösterilir.

### 2.2. Adım Adım Tahmin Alma ve Rapor İndirme

1. Sol menüde **Arayüz Modu** olarak **Son Kullanıcı Modu**'nun seçili olduğundan emin olun.
2. **Ürün Seçin** açılır listesinden planlama yapacağınız ürünü seçin.
3. **Tahmin Süresi** bölümünden `7 Gün`, `14 Gün` veya `28 Gün` seçeneğine tıklayın.
4. İhtiyacınıza göre **Gösterim Birimi** olarak `Kilogram (kg)` ya da `Tahmini Adet` seçin.
5. Ekran otomatik güncellenir; üstteki 4 özet kartı ve ana grafiği inceleyin.
6. Sayfayı aşağı kaydırarak günlük tahmin tablosunu kontrol edin ve tek tıkla raporunuzu indirin.

### 2.3. Ekran Çıktılarının Anlamı

- **4 Özet KPI Kartı:**
  1. **Beklenen Toplam Talep:** Seçilen süre boyunca beklenen toplam satış miktarı; alt satırda **Temkinli – Yüksek Talep** toplam senaryo aralığı yer alır.
  2. **En Yoğun Beklenen Gün:** Tahmin dönemi içinde en yüksek talebin beklendiği tarih, gün adı ve miktarı.
  3. **Önceki Döneme Göre Değişim (%):** Tahmin edilen toplam talebin, hemen önceki aynı uzunluktaki gerçekleşen döneme göre yüzdesel artış/azalış oranı.
  4. **Geçmiş Doğruluk:** Seçili ürün ve süre için geçmiş 12 test dönemindeki ortalama tahmin doğruluk yüzdesi.
- **Ana Grafik:**
  - **Beyaz Çizgi:** Son 60 günün gerçekleşen günlük satışları.
  - **Kesikli Dikey Çizgi:** Tahmin başlangıç tarihi.
  - **Zümrüt Yeşili Çizgi:** Önümüzdeki günler için **Beklenen Talep Tahmini**.
  - **Yarı Saydam Yeşil Band:** Geçmiş hata dağılımından hesaplanan **Temkinli – Yüksek Talep** aralığı (stok güvenlik payı için referans).
- **Günlük Tahmin Tablosu ve İndirme Butonları:**

![Son Kullanıcı Modu Günlük Tahmin Tablosu ve İndirme Butonları](screenshots/02_son_kullanici_tablo_indir.png)

- **Günlük Tahmin Tablosunu İndir (CSV):** Excel veya ERP sistemlerine aktarım için gün bazlı `Tarih`, `Gün Adı`, `Temkinli`, `Beklenen` ve `Yüksek Talep` tablosunu `.csv` olarak indirir.
- **Özet Planlama Raporunu İndir (Markdown):** Toplantı veya e-posta paylaşımı için özet metin ve günlük tabloyu içeren `.md` dosyasını indirir.

---

## 3. Kendi Verini Yükle (CSV) Modu

Bu mod, sistemde tanımlı ürünlerden bağımsız olarak kendi günlük satış/talep verilerinizi yükleyip hızlıca tahmin üretmenizi sağlar.

![Kendi Verini Yükle (CSV) Ekranı](screenshots/03_csv_yukleme_ekrani.png)

### 3.1. Desteklenen Veri Formatı ve Kurallar

- **Dosya Formatı:** Yalnızca `.csv` metin dosyaları desteklenir (Excel `.xlsx` dosyaları önce CSV olarak dışa aktarılmalıdır).
- **Ayırıcı ve Kodlama:** Virgül (`,`) veya noktalı virgül (`;`) ayırıcıları ile UTF-8 / Latin-1 kodlamaları ve ondalık virgül (`125,50`) otomatik algılanır.
- **Gerekli Sütunlar:** En az 1 tarih sütunu (örn. `2024-01-01`) ve 1 sayısal talep/satış sütunu.
- **Otomatik Temizleme:** Aynı tarihe ait birden fazla satır varsa günlük toplam olarak birleştirilir; aradaki eksik takvim günleri `0` ile doldurulur; negatif değerler `0`'a kırpılır.
- **Minimum Veri Uzunluğu:**
  - Tahmin üretebilmek için en az **28 günlük** tarih aralığı gereklidir.
  - `SARIMA_Weekly` modelinin aktif olması için en az **60 günlük** veri gerekir.
- **Örnek Şablon:** Sistemi hemen denemek için sağ üstteki **Örnek CSV Şablonu İndir** butonuna tıklayarak 180 günlük hazır `date,demand` dosyasını indirebilirsiniz.

### 3.2. Adım Adım Kullanım Akışı

1. Sol menüden **Kendi Verini Yükle (CSV)** seçeneğine tıklayın.
2. **Browse files** butonuna tıklayarak (veya sürükleyip bırakarak) `.csv` dosyanızı yükleyin.
3. Dosya yüklendiğinde üstte açılan 4 seçim kutusunu kontrol edin:
   - **Tarih Sütunu:** Tarihe benzeyen sütun otomatik ön-seçilir; gerekirse değiştirin.
   - **Talep / Satış Sütunu:** Sayısal sütun otomatik ön-seçilir; gerekirse değiştirin.
   - **Tahmin Ufku (Gün):** `7 Gün`, `14 Gün` veya `28 Gün` seçin.
   - **Model Seçimi:** Varsayılan olarak hızlı ve dengeli `HoltWinters_Add7` seçilidir; isteğe bağlı `SeasonalNaive_7` veya (`>= 60` gün veride) `SARIMA_Weekly` seçebilirsiniz.
4. Ekranda oluşan 4 KPI kartını, grafiği ve günlük tabloyu inceleyin.
5. Sayfa altındaki **Tahmin Sonuçlarını İndir (CSV)** butonu ile sonuçları bilgisayarınıza kaydedin.

![Özel CSV Tahmin Sonucu](screenshots/04_csv_tahmin_sonucu.png)

---

## 4. Olası Hata ve Uyarı Mesajları Rehberi

Sistem, hatalı dosya veya eksik seçim durumlarında teknik hata ekranı göstermek yerine Türkçe yönlendirici bir pop-up ve uyarı kutusu sunar.

![Türkçe Hata Bildirimi Örneği](screenshots/05_hata_bildirimi_ornegi.png)

| Hata / Uyarı Mesajı | Ne Anlama Gelir? | Ne Yapmalısınız? |
|---|---|---|
| **Yüklenen CSV dosyası boş görünüyor.** | Seçilen dosya 0 bayttır veya içinde hiç satır yoktur. | Veri içeren geçerli bir `.csv` dosyası yükleyin veya **Örnek CSV Şablonu İndir** ile test edin. |
| **Yüklenen dosya geçerli bir CSV metin dosyası değil.** | `.csv` uzantılı olarak adlandırılmış bir Excel (`.xlsx`) veya ikili dosya yüklenmiştir. | Dosyayı Excel'den *Farklı Kaydet → CSV (UTF-8)* biçiminde kaydedip tekrar yükleyin. |
| **CSV dosyası en az bir tarih ve bir talep sütunu (2 sütun) içermelidir.** | Dosyada tek sütun bulunmuştur veya ayırıcı karakter bozuktur. | Dosyanın virgül (`,`) veya noktalı virgül (`;`) ile ayrılmış en az 2 sütun içerdiğini doğrulayın. |
| **Tarih sütunu ile talep sütunu farklı olmalıdır.** | Her iki açılır listede de aynı sütun seçilmiştir. | **Tarih Sütunu** için tarih içeren, **Talep / Satış Sütunu** için sayısal satış içeren farklı sütunlar seçin. |
| **...sütunlarından geçerli satır ayrıştırılamadı.** | Seçilen tarih sütunu tarih formatında değil veya talep sütunu tamamen metin içeriyor. | Sütun seçimlerini kontrol edin; tarihlerin `YYYY-AA-GG` (örn. `2024-01-15`), taleplerin sayısal olduğundan emin olun. |
| **Güvenilir haftalık tahmin için en az 28 günlük veri gereklidir.** | Yüklenen dosyanın tarih aralığı 28 günden kısadır. | En az 4 haftalık (28 gün) günlük geçmiş veri içeren bir dosya yükleyin. |
| **SARIMA_Weekly modeli için en az 60 günlük veri gereklidir.** | Veri seti 28–59 gün arasındadır; SARIMA modeli daha uzun geçmiş gerektirir. | `HoltWinters_Add7` veya `SeasonalNaive_7` modelini kullanın ya da en az 60 günlük veri yükleyin. |
| **Seçilen talep sütunundaki tüm değerler sıfır veya geçersiz.** | Satış sütununda hiç pozitif değer yoktur. | Sıfırdan büyük satış değerleri içeren doğru talep sütununu seçin. |
| **İşlem sırasında beklenmeyen bir sorun oluştu.** | Geçici bir hesaplama veya seçim hatası oluşmuştur. | Seçimlerinizi kontrol edip işlemi tekrarlayın; sorun devam ederse sayfayı yenileyin. |
