# TrafficVision 🚦

Trafik kamerası görüntüsünden/videosundan **gerçek zamanlı araç sayımı, hız tahmini ve şerit yoğunluk analizi** yapan bir bilgisayarlı görü sistemi.

## 🎯 Amaç
Diyarbakır gibi bir şehirde belediye/akıllı şehir projelerine örnek teşkil edecek, düşük maliyetli bir trafik analiz prototipi geliştirmek (NASA Space Apps / akıllı şehir temalı sunumlar için de uygun).

## 🧠 Yaklaşım
1. **Tespit:** YOLOv8 (nano/small, `--model` ile seçilir; güven eşiği `--conf`) ile araç tespiti (araba, kamyon, otobüs, motosiklet sınıfları; `--classes` ile bir kısmı seçilebilir)
2. **Takip:** Merkez-nokta (centroid) tabanlı hafif takipçi ile araçların kare kare takibi (aynı aracı tekrar saymamak için)
3. **Sayım:** Tanımlı bir sanal çizgiyi geçen araçların sınıf ve yön bazında (aşağı / yukarı, ör. gidiş / geliş şeridi) sayılması
4. **Hız tahmini:** Piksel/zaman oranı ve `--meters-per-pixel` (ya da iki referans noktadan `--calibrate`) kalibrasyonu ile yaklaşık hız; `--speed-limit` ile sınırı aşan geçişlerin sayımı
5. **Kayıt ve dashboard:** Geçişler SQLite'a yazılır, Streamlit + Plotly ile görselleştirilir

## 🛠 Teknoloji Yığını
| Katman | Araç |
|---|---|
| Nesne tespiti | Ultralytics YOLOv8 |
| Takip | Centroid tracker (kendi yazımı) |
| Görüntü işleme | OpenCV |
| Dashboard | Streamlit + Plotly |
| Depolama | SQLite (sayım kayıtları) |

## 📁 Proje Yapısı
```
├── detector.py          # YOLOv8 araç tespiti
├── tracker.py           # centroid tabanlı takip
├── speed_estimator.py   # yaklaşık hız hesabı
├── counter.py           # sanal çizgi geçiş sayacı
├── storage.py           # ortak SQLite yolu ve kayıt fonksiyonları
├── main.py              # video analizi + SQLite kaydı
├── app.py               # Streamlit dashboard
├── evaluate_counts.py   # sayımı manuel sayımla karşılaştırma (sınıf / yön doğruluğu, MAE)
├── tests/               # tracker, sayaç, hız tahmini, depolama, CLI ve değerlendirme testleri
└── requirements.txt
```

## 🚀 Kurulum
```bash
pip install -r requirements.txt

# Video analizi (--show ile ekranda gösterir)
python main.py --source videos/kavsak_ornek.mp4 --line-position 0.6 --show

# Daha büyük model ve farklı güven eşiği (varsayılan: yolov8n.pt, 0.4)
python main.py --source videos/kavsak_ornek.mp4 --model yolov8s.pt --conf 0.3

# Hız kalibrasyonu: görüntüde 3.5 m'lik şerit genişliği (100,200)-(170,200) piksellerine denk geliyorsa
python main.py --source videos/kavsak_ornek.mp4 --calibrate 100,200,170,200,3.5

# Hız ihlali: 50 km/h üstündeki geçişleri say (--show ile ihlal eden araçlar kırmızı kutuyla çizilir)
python main.py --source videos/kavsak_ornek.mp4 --calibrate 100,200,170,200,3.5 --speed-limit 50 --summary-json pred.json

# Takip ayarı: 1080p ya da hızlı trafikte araçlar kareler arasında daha çok yer değiştirir
# (varsayılan: --max-distance 80 piksel, --max-disappeared 15 kare)
python main.py --source videos/kavsak_1080p.mp4 --max-distance 150 --max-disappeared 25 --summary-json pred.json

# Hızlı deney: yalnızca ilk 300 kareyi işle (ör. --model / --conf ayarlarını kısa sürede karşılaştırmak için)
python main.py --source videos/kavsak_ornek.mp4 --max-frames 300 --summary-json deneme.json

# Yalnızca belirli araç sınıflarını say (ör. ağır vasıta: otobüs + kamyon; seçenekler: car, motorcycle, bus, truck)
python main.py --source videos/kavsak_ornek.mp4 --classes bus,truck --summary-json agir_vasita.json

# Zaman serisi: geçişleri 15 dakikalık aralıklara böl ve en yoğun (zirve) aralığı bul
python main.py --source videos/kavsak_ornek.mp4 --interval-seconds 900 --summary-json pred.json

# İşaretlenmiş videoyu kaydet (kutular, ID, hız, sayım çizgisi ve sayaçlar; --show gerekmez)
python main.py --source videos/kavsak_ornek.mp4 --save-video ciktilar/kavsak_isaretli.mp4

# Sayım özetini JSON olarak kaydet ve manuel sayımla karşılaştır
python main.py --source videos/kavsak_ornek.mp4 --summary-json pred.json
python evaluate_counts.py --pred pred.json --gt manuel_sayim.json

# Sonucu JSON'a yaz, hedef tutmazsa 1 koduyla çık (CI / toplu deney)
python evaluate_counts.py --pred pred.json --gt manuel_sayim.json --output-json eval.json --strict

# Birden fazla videoda aynı ayarı ölç (dosyalar aynı sırada eşleşir)
python evaluate_counts.py --pred kavsak1.json kavsak2.json --gt kavsak1_gt.json kavsak2_gt.json

# Dashboard (main.py'nin yazdığı veritabanını okur)
streamlit run app.py

# Farklı bir veritabanı dosyası kullanmak için
python main.py --source videos/kavsak_ornek.mp4 --db kayitlar/kavsak1.db
TRAFFICVISION_DB=kayitlar/kavsak1.db streamlit run app.py

# Birim testleri (YOLO/kamera gerektirmez)
python -m pytest -q tests
```

Sayım kayıtları varsayılan olarak repo kökündeki `trafficvision.db` dosyasına yazılır; öncelik sırası `--db` > `TRAFFICVISION_DB` > varsayılan. Her geçiş sınıf, hız ve yön (`down` / `up`) ile kaydedilir; dashboard yön dağılımını da gösterir. Eski sürümün oluşturduğu veritabanlarına `direction` sütunu otomatik eklenir (eski satırlarda boş kalır).

`manuel_sayim.json` biçimi: `{"total": 42, "by_class": {"car": 35, "truck": 4, "bus": 3}}`

`--summary-json` çıktısı buna ek olarak yön bazlı sayımı da içerir: `"by_direction": {"down": 25, "up": 17}` (`down` = görüntüde yukarıdan aşağı geçiş). Sonuçların hangi ayarla üretildiği bilinsin diye `frames`, `source`, `model`, `conf`, `max_frames` (verilmediyse `null`), `classes` (`--classes` ile seçilen sınıflar; verilmediyse `null` = hepsi) ve takip ayarları (`tracker`: `max_distance`, `max_disappeared`) alanları, işleme süresi için de `elapsed_seconds` ve ortalama `processing_fps` (işlenen kare / geçen süre) yazılır. Video dosyalarında kare zamanından hesaplanan `video_seconds` (işlenen kare / video FPS) ve saatlik trafik akışı `flow_per_hour` (toplam geçiş / video süresi × 3600, araç/saat) da yazılır; canlı kamerada FPS bilinmediği için ikisi de `null` olur; böylece farklı `--model` / `--conf` ayarları aynı manuel sayımla `evaluate_counts.py` üzerinden karşılaştırılabilir. Manuel sayıma da isteğe bağlı `"by_direction"` alanı eklenirse `evaluate_counts.py` yön bazlı tahmin / manuel / hata / doğruluk tablosunu da yazdırır; alan yoksa bu bölüm atlanır. Tahmin özetinde `processing_fps` varsa `evaluate_counts.py` işleme hızını `--fps-target` (varsayılan 15) ile karşılaştırıp `TUTTU` / `TUTMADI` yazar. `--output-json` tabloyu, FPS durumunu ve `targets` / `failed` alanlarını JSON'a yazar; `--strict` ölçülebilen bir hedef (sayım doğruluğu ya da FPS) tutmadığında betiği 1 koduyla bitirir. `--target` (0, 1] aralığı dışında ya da `--fps-target` pozitif değilse hata verir. `--pred` ve `--gt` birden fazla dosya alabilir (aynı sırada, eşit sayıda): her video için toplam doğruluk ayrı yazdırılır, sayımlar toplanarak tek tablo hâlinde değerlendirilir (yön tablosu yalnızca bütün manuel sayımlarda `by_direction` varsa, işleme hızı toplam kare / toplam süre olarak) ve hedefler bu birleşik sayıma göre kontrol edilir; `--output-json` raporuna video bazlı sonuçlar `videos` alanında eklenir.

`--interval-seconds` verilirse özet JSON'a `"time_series"` alanı eklenir: `interval_seconds`, her aralık için `start_s` / `end_s` / `total` / `flow_per_hour` içeren `intervals` listesi (geçiş olmayan aralıklar 0 olarak yer alır) ve en çok geçişin olduğu aralık `peak` (hiç geçiş yoksa `null`). Zaman video dosyasında kare zamanından, canlı kamerada analiz başından geçen duvar saatinden hesaplanır; videonun sonunda kısa kalan son aralığın akışı kendi gerçek süresiyle hesaplanır. Trafik mühendisliğindeki "zirve 15 dakika" analizi için `--interval-seconds 900` kullanılabilir.

`--speed-limit` verilirse özet JSON'a `"speeding"` alanı eklenir: `limit_kmh`, `violations` (sınırı aşan geçiş), `measured` / `unmeasured` (hızı ölçülebilen / ölçülemeyen geçiş), `violation_rate` (ihlal / ölçülen) ve `max_speed_kmh`. Hızı ölçülemeyen geçişler ihlal sayılmaz. Hız tahmini yaklaşık olduğu için (bkz. kalibrasyon) bu değerler ceza amaçlı değil, analiz amaçlıdır.

Geçersiz argümanlar (`--line-position` 0-1 dışında, `--conf` 0-1 dışında, `--classes` içinde bilinmeyen sınıf, pozitif olmayan `--meters-per-pixel`, `--speed-limit`, `--max-frames` ya da `--interval-seconds`) video açılmadan hata mesajıyla reddedilir.

> Hız tahmini, video dosyalarında kare zamanını (`kare_no / FPS`) kullanır; böylece işleme hızı gerçek zamandan yavaş olsa bile km/s değeri doğru ölçeklenir. Canlı kamerada duvar saati kullanılır. Çizgiyi geçtiğinde henüz en az iki zamanlı konumu olmayan araçların hızı `0` yerine boş (NULL) kaydedilir; dashboard ortalama/maks. hızı yalnızca ölçülen hızlardan hesaplar ve hızı ölçülemeyen geçiş sayısını ayrıca gösterir.

## 📊 Hedef Metrikler
- Araç sayım doğruluğu: ≥ %90 (manuel sayımla karşılaştırma, `evaluate_counts.py` ile ölçülür; henüz gerçek bir videoda ölçülmedi)
- Gerçek zamanlı işleme: ≥ 15 FPS (GPU'suz orta seviye donanımda; `--summary-json` içindeki `processing_fps` ile ölçülür, `--show` kapalıyken ölçmek daha adil olur)

## 🗺 Yol Haritası
- [ ] ByteTrack ile takip doğruluğunu karşılaştırmak
- [ ] Trafik ışığı ihlali tespiti
- [ ] Yaya geçidi güvenlik analizi
- [ ] Çoklu kamera senkronizasyonu

## 📄 Lisans
MIT
