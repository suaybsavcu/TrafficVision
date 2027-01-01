"""TrafficVision - Ana çalıştırma betiği.

Kullanım:
    python main.py --source videos/kavsak_ornek.mp4 --line-position 0.6
    python main.py --source videos/kavsak_ornek.mp4 --model yolov8s.pt --conf 0.3
    python main.py --source videos/kavsak_ornek.mp4 --speed-limit 50
    python main.py --source videos/kavsak_1080p.mp4 --max-distance 150 --max-disappeared 25
    python main.py --source videos/kavsak_ornek.mp4 --max-frames 300 --summary-json deneme.json
    python main.py --source videos/kavsak_ornek.mp4 --save-video ciktilar/kavsak_isaretli.mp4
    python main.py --source videos/kavsak_ornek.mp4 --classes bus,truck
    python main.py --source videos/kavsak_ornek.mp4 --interval-seconds 60 --summary-json pred.json
"""
import argparse
import json
import time
from pathlib import Path

import cv2

from detector import VEHICLE_CLASSES, VehicleDetector, parse_classes
from tracker import CentroidTracker
from speed_estimator import SpeedEstimator, SpeedingTracker, parse_calibration
from counter import LineCounter
from storage import ENV_VAR, init_db, record_crossing, resolve_db_path


DEFAULT_MODEL = "yolov8n.pt"
DEFAULT_CONF = 0.4
DEFAULT_MAX_DISTANCE = 80.0
DEFAULT_MAX_DISAPPEARED = 15


def processing_stats(frames: int, elapsed_seconds: float) -> dict:
    """Return elapsed time and mean processing FPS for the summary JSON.

    FPS is None when no frame was processed or no time elapsed, so a failed
    run is never reported as fast.
    """
    elapsed = max(0.0, float(elapsed_seconds))
    fps = round(frames / elapsed, 2) if frames > 0 and elapsed > 0 else None
    return {"elapsed_seconds": round(elapsed, 2), "processing_fps": fps}


def traffic_flow(total: int, frames: int, video_fps: float) -> dict:
    """Video süresini ve saatlik trafik akışını (araç/saat) döndürür.

    Süre işleme hızından değil kare zamanından (``kare / FPS``) hesaplanır, böylece
    yavaş bir bilgisayarda da akış doğru ölçeklenir. FPS bilinmiyorsa (canlı kamera)
    ya da hiç kare işlenmediyse ikisi de None olur.
    """
    if not video_fps or video_fps <= 0 or frames <= 0:
        return {"video_seconds": None, "flow_per_hour": None}
    seconds = frames / video_fps
    return {"video_seconds": round(seconds, 2), "flow_per_hour": round(total / seconds * 3600, 1)}


def count_intervals(crossing_times: list[float], interval_seconds: float, duration_seconds: float) -> dict:
    """Geçişleri sabit uzunlukta zaman aralıklarına böler ve en yoğun aralığı bulur.

    ``crossing_times`` her geçişin analiz başından itibaren saniyesidir (video dosyasında
    kare zamanı). Aralıklar ``duration_seconds``'u kapsayacak kadar üretilir; geçiş
    olmayan aralıklar 0 olarak yer alır, böylece trafik zaman içinde çizilebilir.
    Her aralık için ``flow_per_hour`` (aralıktaki geçiş / aralık süresi × 3600) da yazılır;
    video sonunda kısa kalan son aralığın akışı o aralığın gerçek süresiyle hesaplanır.
    ``peak`` en çok geçişin olduğu ilk aralıktır (hiç geçiş yoksa None).
    """
    if interval_seconds <= 0:
        raise ValueError("interval_seconds pozitif olmalı")
    duration = max(float(duration_seconds), max(crossing_times, default=0.0))
    n_bins = max(1, int(-(-duration // interval_seconds)))  # tavan bölme
    counts = [0] * n_bins
    for t in crossing_times:
        counts[min(int(max(t, 0.0) // interval_seconds), n_bins - 1)] += 1
    intervals = []
    for i, count in enumerate(counts):
        start = i * interval_seconds
        end = min((i + 1) * interval_seconds, duration) if duration > 0 else interval_seconds
        length = end - start
        flow = round(count / length * 3600, 1) if length > 0 else None
        intervals.append({"start_s": round(start, 2), "end_s": round(end, 2), "total": count,
                          "flow_per_hour": flow})
    peak = max(intervals, key=lambda item: item["total"])
    return {"interval_seconds": interval_seconds, "intervals": intervals,
            "peak": dict(peak) if peak["total"] > 0 else None}


def write_summary(path: str, summary: dict) -> None:
    """Özeti JSON olarak yazar; klasör yoksa oluşturur (uzun bir analizin sonucu kaybolmasın)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def draw_overlay(frame, tracked: dict, counter: LineCounter, speed_estimator: SpeedEstimator,
                 speeding, line_y: int) -> None:
    """Sayım çizgisini, araç kutularını (ID + hız) ve sayaçları kareye çizer (yerinde değiştirir).

    Hız sınırını aşan araçlar kırmızı, diğerleri mavi kutuyla çizilir.
    """
    cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 255, 0), 2)
    for obj_id, data in tracked.items():
        x1, y1, x2, y2 = map(int, data["bbox"])
        speed = speed_estimator.estimate_speed_kmh(obj_id)
        over = speeding is not None and speed > speeding.limit_kmh
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255) if over else (255, 0, 0), 2)
        cv2.putText(frame, f"ID{obj_id} {speed}km/h", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    cv2.putText(frame, f"Toplam: {counter.total_count}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    dirs = counter.count_by_direction
    cv2.putText(frame, f"Asagi: {dirs['down']}  Yukari: {dirs['up']}", (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)


def open_video_writer(path: str, fps: float, width: int, height: int):
    """İşaretlenmiş kareler için mp4 yazıcı açar; klasör yoksa oluşturur.

    Canlı kamerada FPS bilinmediği için (0) 25 FPS varsayılır.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps if fps and fps > 0 else 25.0,
                             (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Çıktı videosu yazılamıyor: {path}")
    return writer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TrafficVision: araç sayımı, yön ve hız tahmini")
    parser.add_argument("--source", type=str, default="0", help="Video dosyası ya da kamera index'i")
    parser.add_argument("--line-position", type=float, default=0.6, help="Sayım çizgisi (0-1 arası, kare yüksekliğine oran)")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL,
                        help="YOLOv8 ağırlıkları, ör. yolov8n.pt (hızlı) ya da yolov8s.pt (daha doğru) "
                             f"(varsayılan: {DEFAULT_MODEL})")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF,
                        help=f"En düşük tespit güveni, 0-1 (varsayılan: {DEFAULT_CONF})")
    parser.add_argument("--classes", type=str, default=None, metavar="car,truck",
                        help="Yalnızca bu araç sınıflarını tespit et ve say "
                             f"(virgülle; seçenekler: {', '.join(VEHICLE_CLASSES.values())}; varsayılan: hepsi)")
    parser.add_argument("--max-distance", type=float, default=DEFAULT_MAX_DISTANCE, metavar="PIKSEL",
                        help="Takipte bir aracın kareler arasında eşleşebileceği en büyük merkez mesafesi; "
                             f"yüksek çözünürlüklü ya da hızlı trafikte artırın (varsayılan: {DEFAULT_MAX_DISTANCE:g})")
    parser.add_argument("--max-disappeared", type=int, default=DEFAULT_MAX_DISAPPEARED, metavar="KARE",
                        help="Tespit edilemeyen bir aracın takipten düşmeden önce bekleyeceği kare sayısı "
                             f"(varsayılan: {DEFAULT_MAX_DISAPPEARED})")
    parser.add_argument("--meters-per-pixel", type=float, default=0.05)
    parser.add_argument("--calibrate", type=str, default=None, metavar="x1,y1,x2,y2,metre",
                        help="İki piksel noktası ve aralarındaki gerçek mesafe (m); "
                             "verilirse --meters-per-pixel bundan hesaplanır")
    parser.add_argument("--speed-limit", type=float, default=None, metavar="KMH",
                        help="Hız sınırı (km/h); verilirse sınırı aşan geçişler sayılır, "
                             "ekranda kırmızı çizilir ve özete 'speeding' olarak yazılır")
    parser.add_argument("--max-frames", type=int, default=None, metavar="N",
                        help="İlk N kareden sonra dur (hızlı deney / --model ve --conf karşılaştırması); "
                             "varsayılan: videonun tamamı")
    parser.add_argument("--interval-seconds", type=float, default=None, metavar="SANIYE",
                        help="Geçişleri bu uzunlukta zaman aralıklarına böl ve en yoğun aralığı bul "
                             "(ör. 900 = 15 dakikalık zirve); özete 'time_series' olarak yazılır")
    parser.add_argument("--show", action="store_true", help="Görüntüyü ekranda göster")
    parser.add_argument("--save-video", type=str, default=None, metavar="CIKTI.mp4",
                        help="Kutular, sayım çizgisi ve sayaçlar çizilmiş videoyu kaydet (demo / hata analizi için)")
    parser.add_argument("--summary-json", type=str, default=None,
                        help="Sayım özetini JSON olarak kaydet (evaluate_counts.py ile kullanılır)")
    parser.add_argument("--db", type=str, default=None,
                        help=f"SQLite dosyası (varsayılan: ${ENV_VAR} ya da repo kökündeki trafficvision.db)")
    return parser


def parse_args(argv=None) -> argparse.Namespace:
    """Argümanları ayrıştırır ve doğrular; geçersiz değerde açıklayıcı mesajla çıkar."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 < args.line_position < 1.0:
        parser.error("--line-position 0 ile 1 arasında olmalı (kare yüksekliğine oran)")
    if not 0.0 < args.conf <= 1.0:
        parser.error("--conf 0 ile 1 arasında olmalı")
    args.class_ids = None
    if args.classes is not None:
        try:
            args.class_ids = parse_classes(args.classes)
        except ValueError as exc:
            parser.error(f"--classes: {exc}")
    if args.max_distance <= 0:
        parser.error("--max-distance pozitif olmalı (piksel)")
    if args.max_disappeared < 0:
        parser.error("--max-disappeared negatif olamaz")
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames pozitif olmalı")
    if args.interval_seconds is not None and args.interval_seconds <= 0:
        parser.error("--interval-seconds pozitif olmalı")
    if args.meters_per_pixel <= 0:
        parser.error("--meters-per-pixel pozitif olmalı")
    if args.speed_limit is not None and args.speed_limit <= 0:
        parser.error("--speed-limit pozitif olmalı (km/h)")
    if args.calibrate:
        try:
            args.meters_per_pixel = parse_calibration(args.calibrate)
        except ValueError as exc:
            parser.error(f"--calibrate: {exc}")
        print(f"Kalibrasyon: {args.meters_per_pixel:.4f} m/piksel")
    return args


def main(argv=None):
    args = parse_args(argv)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Video kaynağı açılamadı: {args.source}")

    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # Video dosyalarında hız hesabı için kare zamanını kullan (işleme hızından bağımsız).
    video_fps = cap.get(cv2.CAP_PROP_FPS) if isinstance(source, str) else 0.0
    use_video_time = video_fps and video_fps > 0
    line_y = int(frame_height * args.line_position)

    detector = VehicleDetector(model_path=args.model, conf=args.conf, classes=args.class_ids)
    tracker = CentroidTracker(max_disappeared=args.max_disappeared, max_distance=args.max_distance)
    speed_estimator = SpeedEstimator(meters_per_pixel=args.meters_per_pixel)
    counter = LineCounter(line_y=line_y)
    speeding = SpeedingTracker(args.speed_limit) if args.speed_limit else None

    db_path = resolve_db_path(args.db)
    conn = init_db(db_path)
    print(f"Sayım kayıtları: {db_path}")

    writer = None
    if args.save_video:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        writer = open_video_writer(args.save_video, video_fps, width, frame_height)

    frame_idx = 0
    start_time = time.time()
    crossing_times: list[float] = []  # analiz başından itibaren her geçişin saniyesi (--interval-seconds)

    try:
        while args.max_frames is None or frame_idx < args.max_frames:
            ret, frame = cap.read()
            if not ret:
                break

            detections = detector.detect(frame)
            tracked = tracker.update(detections)

            frame_time = frame_idx / video_fps if use_video_time else None
            for obj_id, data in tracked.items():
                speed_estimator.update(obj_id, data["centroid"], timestamp=frame_time)

            new_crossings = counter.update(tracked)

            if new_crossings > 0:
                # counted_ids bir set olduğu için sırasızdır; bu karede geçen araçları
                # (ve sınıflarını) doğrudan sayaçtan al.
                for obj_id, vehicle_class, direction in counter.last_crossings:
                    # Hız geçmişi yetersizse NULL kaydet; 0.0 ortalama hızı aşağı çeker.
                    speed = speed_estimator.speed_or_none(obj_id)
                    record_crossing(conn, time.time(), vehicle_class, speed, direction=direction)
                    crossing_times.append(frame_time if frame_time is not None else time.time() - start_time)
                    if speeding is not None and speeding.add(speed):
                        print(f"Hız ihlali: ID{obj_id} {vehicle_class} {speed} km/h > {args.speed_limit} km/h")
                conn.commit()

            # Takipten tamamen düşen araçların hız geçmişini ve sayaç durumunu temizle (bellek sızıntısını önler).
            # Birkaç kare kaybolan ama hâlâ takipte olan araçların geçmişi korunur.
            speed_estimator.cleanup(active_ids=tracker.objects.keys())
            counter.cleanup(active_ids=tracker.objects.keys())

            if args.show or writer is not None:
                draw_overlay(frame, tracked, counter, speed_estimator, speeding, line_y)
            if writer is not None:
                writer.write(frame)
            if args.show:
                cv2.imshow("TrafficVision", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
            if frame_idx % 100 == 0:
                fps = frame_idx / (time.time() - start_time)
                print(f"Kare {frame_idx} - FPS: {fps:.1f} - Toplam sayım: {counter.summary()}")
    except KeyboardInterrupt:
        # Canlı kamerada durdurmanın tek yolu Ctrl+C; o ana kadarki sayım ve özet kaybolmasın.
        print("Durduruldu, özet yazılıyor.")

    elapsed = time.time() - start_time
    cap.release()
    if writer is not None:
        writer.release()
        print(f"İşaretlenmiş video kaydedildi: {args.save_video}")
    conn.close()
    cv2.destroyAllWindows()
    print("Bitti. Özet:", counter.summary(include_direction=True))
    if speeding is not None:
        print("Hız ihlali özeti:", speeding.summary())

    if args.summary_json:
        summary = dict(counter.summary(include_direction=True), frames=frame_idx, source=args.source,
                       model=args.model, conf=args.conf, max_frames=args.max_frames,
                       classes=[VEHICLE_CLASSES[c] for c in args.class_ids] if args.class_ids else None,
                       tracker={"max_distance": args.max_distance, "max_disappeared": args.max_disappeared},
                       **processing_stats(frame_idx, elapsed),
                       **traffic_flow(counter.total_count, frame_idx, video_fps if use_video_time else 0.0))
        if speeding is not None:
            summary["speeding"] = speeding.summary()
        if args.interval_seconds is not None:
            # Video dosyasında süre kare zamanından, canlı kamerada duvar saatinden gelir.
            duration = summary["video_seconds"] if summary["video_seconds"] is not None else elapsed
            summary["time_series"] = count_intervals(crossing_times, args.interval_seconds, duration)
        write_summary(args.summary_json, summary)
        print(f"Özet kaydedildi: {args.summary_json}")


if __name__ == "__main__":
    main()
