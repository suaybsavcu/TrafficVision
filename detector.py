"""TrafficVision - YOLOv8 tabanlı araç tespiti."""

# COCO sınıflarında araçlarla ilgili id'ler
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def parse_classes(text: str) -> list:
    """``"car,truck"`` gibi virgüllü sınıf adlarını COCO id listesine çevirir (sıralı, tekrarsız).

    Bilinmeyen ya da boş bir ad ``ValueError`` verir; böylece yazım hatası sessizce
    hiçbir aracı saymayan bir analize dönüşmez.
    """
    name_to_id = {name: cls_id for cls_id, name in VEHICLE_CLASSES.items()}
    names = [n.strip().lower() for n in text.split(",")]
    unknown = [n for n in names if n not in name_to_id]
    if unknown:
        raise ValueError(f"bilinmeyen sınıf: {', '.join(unknown) or '(boş)'}; "
                         f"geçerli sınıflar: {', '.join(name_to_id)}")
    return sorted({name_to_id[n] for n in names})


class VehicleDetector:
    def __init__(self, model_path: str = "yolov8n.pt", conf: float = 0.4, classes=None):
        """``model_path``: YOLOv8 ağırlıkları (ör. ``yolov8n.pt`` hızlı, ``yolov8s.pt`` daha doğru;
        yerel dosya yoksa Ultralytics indirir). ``conf``: en düşük tespit güveni (0-1].
        ``classes``: tespit edilecek COCO sınıf id'leri (varsayılan: tüm araç sınıfları).
        """
        if not 0.0 < conf <= 1.0:
            raise ValueError(f"conf 0 ile 1 arasında olmalı, verilen: {conf}")
        classes = list(VEHICLE_CLASSES) if classes is None else list(classes)
        if not classes or any(c not in VEHICLE_CLASSES for c in classes):
            raise ValueError(f"classes yalnızca araç sınıfı id'leri içermeli: {list(VEHICLE_CLASSES)}")
        # ultralytics ağır bir bağımlılık; yalnızca dedektör oluşturulunca içe aktarılır
        # (main.py'nin argüman ayrıştırması ve testleri YOLO kurulu olmadan çalışabilsin).
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.conf = conf
        self.classes = classes

    def detect(self, frame):
        """Tek bir kare üzerinde araç tespiti yapar.

        Döndürür: [{"bbox": (x1,y1,x2,y2), "class": str, "conf": float}, ...]
        """
        results = self.model.predict(frame, conf=self.conf, classes=self.classes, verbose=False)
        detections = []

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(float, box.xyxy[0])
                detections.append({
                    "bbox": (x1, y1, x2, y2),
                    "class": VEHICLE_CLASSES.get(cls_id, "unknown"),
                    "conf": conf,
                })

        return detections


if __name__ == "__main__":
    import sys
    import cv2

    detector = VehicleDetector()
    cap = cv2.VideoCapture(sys.argv[1] if len(sys.argv) > 1 else 0)
    ret, frame = cap.read()
    if ret:
        detections = detector.detect(frame)
        print(f"{len(detections)} araç tespit edildi:")
        for d in detections:
            print(f"  {d['class']} (conf={d['conf']:.2f}) @ {d['bbox']}")
    cap.release()
