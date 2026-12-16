"""TrafficVision - Sanal çizgi geçiş sayacı."""


class LineCounter:
    def __init__(self, line_y: float):
        """line_y: sayım çizgisinin kare yüksekliğine oranı (0.0 - 1.0) yerine mutlak piksel y'si."""
        self.line_y = line_y
        self.counted_ids = set()
        self.last_position = {}  # object_id -> son y konumu
        self.count_by_class = {}
        # Yön bazlı sayım: "down" = görüntüde yukarıdan aşağı (y artıyor), "up" = aşağıdan yukarı.
        # Tek kameralı bir yolda iki şeridi (gidiş / geliş) ayrı saymak için kullanılır.
        self.count_by_direction = {"down": 0, "up": 0}
        # Son update() çağrısında çizgiyi geçen (object_id, sınıf, yön) üçlüleri, geçiş sırasıyla.
        self.last_crossings: list[tuple[int, str, str]] = []

    def update(self, tracked_objects: dict) -> int:
        """tracked_objects: {object_id: {"centroid":(x,y), "class": str}}
        Döndürür: bu karede yeni sayılan araç sayısı
        """
        new_count = 0
        self.last_crossings = []

        for object_id, data in tracked_objects.items():
            cy = data["centroid"][1]
            prev_y = self.last_position.get(object_id)

            if prev_y is not None and object_id not in self.counted_ids:
                # Çizgiyi yukarıdan aşağı ya da aşağıdan yukarı geçiş kontrolü
                direction = None
                if prev_y < self.line_y <= cy:
                    direction = "down"
                elif prev_y > self.line_y >= cy:
                    direction = "up"
                if direction is not None:
                    self.counted_ids.add(object_id)
                    cls = data.get("class", "vehicle")
                    self.count_by_class[cls] = self.count_by_class.get(cls, 0) + 1
                    self.count_by_direction[direction] += 1
                    self.last_crossings.append((object_id, cls, direction))
                    new_count += 1

            self.last_position[object_id] = cy

        return new_count

    @property
    def total_count(self) -> int:
        return len(self.counted_ids)

    def summary(self, include_direction: bool = False) -> dict:
        """Sayım özeti. ``include_direction=True`` ise ``by_direction`` ({"down", "up"}) de eklenir."""
        result = {"total": self.total_count, "by_class": dict(self.count_by_class)}
        if include_direction:
            result["by_direction"] = dict(self.count_by_direction)
        return result
