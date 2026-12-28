# Talep Tahmini ve Analitik Arayüz Sistemi – Veri Kalitesi ve Temizleme Raporu

## 1. Boru Hattı Özeti
- **Ham Veri Kaynağı:** `/home/emre/Desktop/test`
- **Okunan Ham Excel Dosyası Sayısı:** `15` (5 ürün × 3 yıl: 2020–2022)
- **Üretilen Toplam Satır Sayısı:** `5480` (5 ürün × 1.096 gün)
- **Parquet Çıktısı:** `/home/emre/.gemini/antigravity/brain/fcb7ca46-8744-4b33-97e6-7ebbc8804747/scratch/talep_tahmini_sistemi/data/processed/clean_daily_demand.parquet`
- **CSV Çıktısı:** `/home/emre/.gemini/antigravity/brain/fcb7ca46-8744-4b33-97e6-7ebbc8804747/scratch/talep_tahmini_sistemi/data/processed/clean_daily_demand.csv`
- **Doğrulama Durumu:** `BAŞARILI (TÜM KONTROLLER GEÇTİ)`

## 2. Kapsam Dışı Bırakılan Ürünler ve Gerekçeleri

| Ürün | Durum | Dışlama Gerekçesi |
|---|---|---|
| `product 4` | Hariç Tutuldu | 2022 dosyası 5 Ekim 2022 kesimli çift yıl (2021+2022) toplamı ve 6 Ekim–31 Aralık arası birebir 2021 kopyası içerdiği için veri bütünlüğü şüpheli. |
| `product 6` | Hariç Tutuldu | 2020 verisi product 7 ile %100 aynı, 2021 dosyası 2020+2021 çift sayımı ve geçersiz '29 February 2021' satırı içeriyor; 2022 ise 4 Aralık'a kadar product 7 ile %100 aynı. |

## 3. Dahil Edilen 5 Ürünün Özet İstatistikleri (`demand_kg`)

| Ürün (`product_id`) | Satır | Gözlenen Gün | Kapalı Tatil (`is_holiday_closed=1`) | Kırpılan Negatif (`was_negative_net_sales=1`) | Epsilon Yuvarlama | Ortalama (kg) | Medyan (kg) | Std (kg) | Min (kg) | Max (kg) | Birim Ağırlık (kg) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `product_1` | 1096 | 1087 | 9 | 4 | 0 | 1715.83 | 1703.70 | 759.68 | 0.00 | 4978.80 | 0.60 |
| `product_2` | 1096 | 1085 | 11 | 1 | 0 | 791.14 | 764.00 | 391.48 | 0.00 | 2509.00 | 1.00 |
| `product_3` | 1096 | 1087 | 9 | 5 | 1 | 613.89 | 568.50 | 315.64 | 0.00 | 1983.60 | 0.60 |
| `product_5` | 1096 | 1086 | 10 | 3 | 1 | 481.44 | 435.60 | 271.00 | 0.00 | 1716.60 | 0.60 |
| `product_7` | 1096 | 1087 | 9 | 1 | 0 | 935.10 | 935.33 | 383.29 | 0.00 | 2245.32 | 0.22 |

## 4. Otomatik Veri Kalitesi Doğrulama Sonuçları

| Kontrol | Durum | Detay |
|---|---|---|
| Standart Sütun Şeması | **GEÇTİ** | Beklenen 9 sütun, bulunan: ['date', 'product_id', 'demand_kg', 'raw_demand_kg', 'points_of_distribution', 'returns_ratio', 'is_holiday_closed', 'was_negative_net_sales', 'unit_weight_kg'] |
| Toplam Satır Sayısı (5 x 1.096 = 5.480) | **GEÇTİ** | Satır sayısı = 5480 (beklenen: 5480) |
| Ürün Kapsamı (product_4 ve product_6 Hariç) | **GEÇTİ** | Bulunan ürünler: ['product_1', 'product_2', 'product_3', 'product_5', 'product_7'] |
| Kesintisiz 1.096 Günlük Takvim ve Tekillik | **GEÇTİ** | Yinelenen (product_id, date): 0, takvim uyuşmayan ürün: [] |
| demand_kg Boş ve Negatif Değer Kontrolü | **GEÇTİ** | NaN=0, Negatif=0 |
| İkili Bayrak Alanları (0/1) | **GEÇTİ** | is_holiday_closed toplam=48, was_negative_net_sales toplam=14 |
| product_5 2022 Özet Satırı Temizliği | **GEÇTİ** | product_5 maks. demand_kg = 1716.60 kg (özet satırı 33.535,20 kg hariç) |
| product_1 & product_2 (2020) Sütun Kayması Düzeltmesi | **GEÇTİ** | p1_2020 returns dolu=362, p2_2020 returns dolu=362, p2_2020 POD ort=141.63 |
| Birim Ağırlık (unit_weight_kg) Eşleşmesi | **GEÇTİ** | Beklenen ağırlıklar: {'product_1': 0.6, 'product_2': 1.0, 'product_3': 0.6, 'product_5': 0.6, 'product_7': 0.22} |

## 5. Uygulanan Şema Düzeltme ve Temizleme Kayıtları

- product 1 2020.xlsx: sütun kayması düzeltildi (percentage_difference_daily_unit_sales_kg -> daily_unit_returns_kg).
- product 1 2020.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 1 2021.xlsx: 6 adet başlıksız (Unnamed) sütun çıkarıldı.
- product 1 2021.xlsx: 2 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 1 2022.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 2 2020.xlsx: sütun kayması düzeltildi (daily_unit_returns_kg ve points_of_distribution doğru sütunlara taşındı).
- product 2 2021.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 2 2022.xlsx: 'previous_points_of_distribution' -> 'previous_year_points_of_distribution' yeniden adlandırıldı.
- product 2 2022.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 3 2020.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 3 2021.xlsx: 2 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 3 2022.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 5 2020.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 5 2021.xlsx: 2 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 5 2022.xlsx: 1 adet toplam/özet satırı (Day/Month/Year boş, satır 367) çıkarıldı.
- product 5 2022.xlsx: 87 satırdaki eksik Year değeri 2022 olarak dolduruldu.
- product 5 2022.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 7 2021.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
- product 7 2022.xlsx: 1 adet sonsuzluk ('Infinity'/'∞') değeri NaN'a dönüştürüldü.
