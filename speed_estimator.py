"""TrafficVision - Piksel hareketinden yaklaşık hız tahmini.

Not: Gerçek hız için kamera kalibrasyonu (piksel/metre oranı) gereklidir.
Burada basit bir "meters_per_pixel" varsayımıyla yaklaşık değer üretiriz.
"""
import time
from collections import deque
from typing import Optional, Sequence, Tuple


def meters_per_pixel_from_reference(p1: Tuple[float, float], p2: Tuple[float, float],
                                    distance_m: float) -> float:
    """Kalibrasyon: görüntüdeki iki nokta arası bilinen gerçek mesafeden metre/piksel oranı.

    Örn. bir şerit çizgisinin iki ucu (piksel) ve gerçek uzunluğu (metre).
    """
    if distance_m <= 0:
        raise ValueError(f"distance_m must be positive, got {distance_m}")
    pixel_dist = ((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2) ** 0.5
    if pixel_dist == 0:
        raise ValueError("reference points must be different pixels")
    return distance_m / pixel_dist


def parse_calibration(value: str) -> float:
    """Parse ``"x1,y1,x2,y2,metre"`` (``--calibrate`` formatı) into meters per pixel."""
    parts: Sequence[str] = [p.strip() for p in value.split(",")]
    if len(parts) != 5:
        raise ValueError(f"expected 'x1,y1,x2,y2,meters', got {value!r}")
    x1, y1, x2, y2, meters = (float(p) for p in parts)
    return meters_per_pixel_from_reference((x1, y1), (x2, y2), meters)


class SpeedingTracker:
    """Hız sınırını aşan geçişleri sayar (``--speed-limit``).

    Yalnızca ölçülebilen hızlar (``None`` olmayan) değerlendirilir; hızı ölçülemeyen
    geçişler ihlal sayılmaz ama ``unmeasured`` altında ayrıca raporlanır.
    """

    def __init__(self, limit_kmh: float):
        if limit_kmh <= 0:
            raise ValueError(f"limit_kmh must be positive, got {limit_kmh}")
        self.limit_kmh = float(limit_kmh)
        self.measured = 0
        self.unmeasured = 0
        self.violations = 0
        self.max_speed: Optional[float] = None

    def add(self, speed_kmh: Optional[float]) -> bool:
        """Bir geçişin hızını ekler; sınır aşıldıysa True döner."""
        if speed_kmh is None:
            self.unmeasured += 1
            return False
        self.measured += 1
        if self.max_speed is None or speed_kmh > self.max_speed:
            self.max_speed = speed_kmh
        if speed_kmh > self.limit_kmh:
            self.violations += 1
            return True
        return False

    def summary(self) -> dict:
        rate = self.violations / self.measured if self.measured else None
        return {
            "limit_kmh": self.limit_kmh,
            "violations": self.violations,
            "measured": self.measured,
            "unmeasured": self.unmeasured,
            "violation_rate": rate,
            "max_speed_kmh": self.max_speed,
        }


class SpeedEstimator:
    def __init__(self, meters_per_pixel: float = 0.05, history_len: int = 5):
        """
        meters_per_pixel: kameranın baktığı alanda 1 pikselin kaç metreye denk geldiği.
        Bu değer, gerçek dünyada bilinen bir referans mesafe (örn. şerit genişliği ~3.5m)
        ile kalibre edilmelidir.
        """
        self.meters_per_pixel = meters_per_pixel
        self.history_len = history_len
        self.track_history = {}  # object_id -> deque of (centroid, timestamp)

    def update(self, object_id, centroid, timestamp: Optional[float] = None) -> None:
        """Bir nesnenin yeni konumunu kaydeder.

        timestamp: saniye cinsinden zaman damgası. Video dosyalarında kare zamanı
        (frame_idx / fps) verilmelidir; aksi halde işleme hızı gerçek zamandan
        farklı olduğunda (örn. CPU'da YOLO) hız yanlış hesaplanır. Verilmezse
        duvar saati (time.time()) kullanılır — canlı kamera için uygundur.
        """
        now = time.time() if timestamp is None else float(timestamp)
        if object_id not in self.track_history:
            self.track_history[object_id] = deque(maxlen=self.history_len)
        self.track_history[object_id].append((centroid, now))

    def has_estimate(self, object_id) -> bool:
        """True if the object has at least two timed positions (a real speed can be computed)."""
        history = self.track_history.get(object_id)
        return bool(history) and len(history) >= 2 and history[-1][1] > history[0][1]

    def speed_or_none(self, object_id) -> Optional[float]:
        """Speed in km/h, or ``None`` when there is not enough history yet.

        Use this when storing results: ``estimate_speed_kmh`` returns ``0.0`` for unknown
        speeds (fine for the overlay), which would bias the average speed downwards.
        """
        return self.estimate_speed_kmh(object_id) if self.has_estimate(object_id) else None

    def estimate_speed_kmh(self, object_id) -> float:
        history = self.track_history.get(object_id)
        if not history or len(history) < 2:
            return 0.0

        (x1, y1), t1 = history[0]
        (x2, y2), t2 = history[-1]

        dt = t2 - t1
        if dt <= 0:
            return 0.0

        pixel_dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        meters = pixel_dist * self.meters_per_pixel
        mps = meters / dt
        kmh = mps * 3.6
        return round(kmh, 1)

    def cleanup(self, active_ids):
        stale = [oid for oid in self.track_history if oid not in active_ids]
        for oid in stale:
            del self.track_history[oid]
