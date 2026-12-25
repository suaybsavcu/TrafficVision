"""TrafficVision - Kayıtlardaki zaman damgalarını yerel saate çevirme."""
from datetime import datetime, tzinfo
from typing import Iterable, Optional


def local_datetimes(timestamps: Iterable[float], tz: Optional[tzinfo] = None) -> list[datetime]:
    """Unix zaman damgalarını yerel saate çevirir (`tz` verilmezse bilgisayarın saat dilimi).

    ``pd.to_datetime(unit="s")`` UTC döndürür; Türkiye'de saatlik yoğunluk grafiği
    3 saat kayar ve 08:00 yoğunluğu 05:00'te görünürdü.
    """
    return [datetime.fromtimestamp(t, tz).replace(tzinfo=None) for t in timestamps]
