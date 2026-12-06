# TrafficVision 🚦

Trafik kamerası görüntüsünden/videosundan **gerçek zamanlı araç sayımı, hız tahmini ve şerit yoğunluk analizi** yapan bir bilgisayarlı görü sistemi.

## 🎯 Amaç
Diyarbakır gibi bir şehirde belediye/akıllı şehir projelerine örnek teşkil edecek, düşük maliyetli bir trafik analiz prototipi geliştirmek (NASA Space Apps / akıllı şehir temalı sunumlar için de uygun).

## 🧠 Yaklaşım
1. **Tespit:** YOLOv8 (nano/small) ile araç tespiti (araba, kamyon, otobüs, motosiklet sınıfları)
2. **Takip:** Merkez-nokta (centroid) tabanlı hafif takipçi ile araçların kare kare takibi (aynı aracı tekrar saymamak için)
3. **Sayım:** Tanımlı bir sanal çizgiyi geçen araçların sayılması
4. **Hız tahmini:** Piksel/zaman oranı ve `--meters-per-pixel` kalibrasyonu ile yaklaşık hız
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
├── main.py              # video analizi + SQLite kaydı
├── app.py               # Streamlit dashboard
├── tests/test_core.py   # tracker, sayaç ve hız tahmini birim testleri
└── requirements.txt
```

## 🚀 Kurulum
```bash
pip install -r requirements.txt

# Video analizi (--show ile ekranda gösterir)
python main.py --source videos/kavsak_ornek.mp4 --line-position 0.6 --show

# Dashboard
streamlit run app.py

# Birim testleri (YOLO/kamera gerektirmez)
python -m pytest -q tests
```

> Hız tahmini, video dosyalarında kare zamanını (`kare_no / FPS`) kullanır; böylece işleme hızı gerçek zamandan yavaş olsa bile km/s değeri doğru ölçeklenir. Canlı kamerada duvar saati kullanılır.

## 📊 Hedef Metrikler
- Araç sayım doğruluğu: ≥ %90 (manuel sayımla karşılaştırma)
- Gerçek zamanlı işleme: ≥ 15 FPS (GPU'suz orta seviye donanımda)

## 🗺 Yol Haritası
- [ ] ByteTrack ile takip doğruluğunu karşılaştırmak
- [ ] Trafik ışığı ihlali tespiti
- [ ] Yaya geçidi güvenlik analizi
- [ ] Çoklu kamera senkronizasyonu

## 📄 Lisans
MIT
