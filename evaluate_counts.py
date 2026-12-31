"""TrafficVision - Sayım doğruluğunu manuel sayımla karşılaştırır.

README'deki hedef metrik ("sayım doğruluğu >= %90, manuel sayımla karşılaştırma")
bu betikle ölçülür.

Kullanım:
    python main.py --source videos/kavsak_ornek.mp4 --summary-json pred.json
    python evaluate_counts.py --pred pred.json --gt manuel_sayim.json
    python evaluate_counts.py --pred v1.json v2.json --gt v1_gt.json v2_gt.json   # birden fazla video

Her iki JSON da şu biçimdedir (main.py'nin --summary-json çıktısı ile aynı):
    {"total": 42, "by_class": {"car": 35, "truck": 4, "bus": 3}}

Manuel sayımda isteğe bağlı "by_direction" alanı varsa ({"down": 25, "up": 17})
yön bazlı sayım da değerlendirilir; yoksa bu bölüm atlanır.

Tahmin JSON'unda "processing_fps" varsa (main.py --summary-json yazar) işleme hızı
--fps-target ile (varsayılan 15 FPS) karşılaştırılır.

Birden fazla video verilirse (--pred ve --gt aynı sırada, eşit sayıda) her video için
toplam doğruluk ayrı yazdırılır, sayımlar toplanıp tek bir tablo olarak değerlendirilir ve
hedefler bu birleşik sayıma göre kontrol edilir. Tek videoda iyi çıkan bir ayar başka
kavşakta kötü olabilir; bu mod ayarı birkaç videoda birden ölçmeyi sağlar.

--output-json ile sonuç tablosu ve hedef durumları JSON olarak kaydedilir; --strict
verilirse ölçülebilen bir hedef tutmadığında betik 1 koduyla çıkar (CI / toplu deney için).
"""
import argparse
import json
import os
import sys
from typing import Dict, List, Optional


def count_accuracy(pred: int, gt: int) -> Optional[float]:
    """1 - |pred - gt| / gt, 0'ın altına düşmez. gt = 0 ise tanımsız (None)."""
    if pred < 0 or gt < 0:
        raise ValueError(f"Counts must be non-negative, got pred={pred}, gt={gt}")
    if gt == 0:
        return None
    return max(0.0, 1.0 - abs(pred - gt) / gt)


def _compare_groups(pred_counts: Dict, gt_counts: Dict) -> Dict[str, Dict]:
    """Anahtar bazında (sınıf ya da yön) pred, gt, hata ve doğruluk tablosu üretir."""
    per_key = {}
    for key in sorted(set(pred_counts) | set(gt_counts)):
        p, g = int(pred_counts.get(key, 0)), int(gt_counts.get(key, 0))
        per_key[key] = {"pred": p, "gt": g, "error": p - g, "accuracy": count_accuracy(p, g)}
    return per_key


def compare_counts(pred: Dict, gt: Dict) -> Dict:
    """Tahmini ve manuel sayım özetlerini karşılaştırır.

    Döndürür: toplam için ve her sınıf için pred, gt, hata (pred - gt) ve doğruluk,
    ayrıca sınıflar üzerinden ortalama mutlak hata (MAE). Manuel sayımda
    "by_direction" varsa aynı tablo yönler için "per_direction" altında döner,
    yoksa "per_direction" None olur.
    """
    pred_by_class = pred.get("by_class", {})
    gt_by_class = gt.get("by_class", {})
    per_class = _compare_groups(pred_by_class, gt_by_class)
    gt_by_direction = gt.get("by_direction")
    per_direction = (
        _compare_groups(pred.get("by_direction", {}), gt_by_direction) if gt_by_direction is not None else None
    )

    pred_total = int(pred.get("total", sum(pred_by_class.values())))
    gt_total = int(gt.get("total", sum(gt_by_class.values())))
    mae = sum(abs(m["error"]) for m in per_class.values()) / len(per_class) if per_class else 0.0
    return {
        "total": {
            "pred": pred_total,
            "gt": gt_total,
            "error": pred_total - gt_total,
            "accuracy": count_accuracy(pred_total, gt_total),
        },
        "per_class": per_class,
        "class_mae": mae,
        "per_direction": per_direction,
    }


def _sum_counts(dicts: List[Dict]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for d in dicts:
        for key, value in d.items():
            out[key] = out.get(key, 0) + int(value)
    return out


def merge_summaries(summaries: List[Dict]) -> Dict:
    """Birden fazla videonun sayım özetini tek bir özette toplar.

    "total" ve "by_class" toplanır. "by_direction" yalnızca bütün özetlerde varsa
    toplanır (bir videoda yön sayımı yoksa birleşik yön doğruluğu yanıltıcı olur).
    "processing_fps", bütün özetlerde "frames" ve "elapsed_seconds" varsa toplam kare /
    toplam süre olarak hesaplanır; yoksa alan yazılmaz.
    """
    if not summaries:
        raise ValueError("merge_summaries needs at least one summary")
    by_class = _sum_counts([s.get("by_class", {}) for s in summaries])
    merged: Dict = {
        "total": sum(int(s.get("total", sum(s.get("by_class", {}).values()))) for s in summaries),
        "by_class": by_class,
    }
    if all("by_direction" in s for s in summaries):
        merged["by_direction"] = _sum_counts([s["by_direction"] for s in summaries])
    if all(s.get("frames") is not None and s.get("elapsed_seconds") for s in summaries):
        frames = sum(int(s["frames"]) for s in summaries)
        elapsed = sum(float(s["elapsed_seconds"]) for s in summaries)
        merged["processing_fps"] = round(frames / elapsed, 2) if frames > 0 and elapsed > 0 else None
    return merged


def per_video_accuracy(preds: List[Dict], gts: List[Dict]) -> List[Dict]:
    """Her video çifti için toplam tahmin, manuel sayım ve doğruluk."""
    if len(preds) != len(gts):
        raise ValueError(f"got {len(preds)} prediction files for {len(gts)} manual counts")
    rows = []
    for pred, gt in zip(preds, gts):
        t = compare_counts(pred, gt)["total"]
        rows.append({"pred": t["pred"], "gt": t["gt"], "error": t["error"], "accuracy": t["accuracy"]})
    return rows


def fps_status(pred: Dict, target_fps: float) -> Optional[Dict]:
    """Tahmin özetindeki işleme hızını hedefle karşılaştırır.

    "processing_fps" yoksa ya da None ise (eski özetler, boş video) None döner.
    """
    fps = pred.get("processing_fps")
    if fps is None:
        return None
    fps = float(fps)
    return {"fps": fps, "target": target_fps, "met": fps >= target_fps}


def target_status(result: Dict, target: float, speed: Optional[Dict]) -> Dict:
    """Sayım ve FPS hedeflerinin durumunu döndürür.

    Her hedef için True / False, ölçülemiyorsa (gt toplamı 0, processing_fps yok) None.
    "failed" listesi tutmayan hedeflerin adlarını içerir.
    """
    acc = result["total"]["accuracy"]
    status = {
        "count_accuracy": None if acc is None else acc >= target,
        "fps": None if speed is None else speed["met"],
    }
    failed: List[str] = [name for name, ok in status.items() if ok is False]
    return {"targets": status, "failed": failed}


def _load_json(path: str) -> Dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _fmt(acc: Optional[float]) -> str:
    return "  n/a" if acc is None else f"{acc * 100:5.1f}%"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare TrafficVision counts with a manual count.")
    parser.add_argument("--pred", required=True, nargs="+",
                        help="main.py --summary-json çıktısı (birden fazla video için birden fazla dosya)")
    parser.add_argument("--gt", required=True, nargs="+",
                        help="Manuel sayım JSON dosyası (--pred ile aynı sırada)")
    parser.add_argument("--target", type=float, default=0.90, help="Hedef toplam sayım doğruluğu (0-1)")
    parser.add_argument("--fps-target", type=float, default=15.0,
                        help="Hedef işleme hızı (FPS); tahmin özetinde processing_fps varsa kontrol edilir")
    parser.add_argument("--output-json", default=None, help="Karşılaştırma sonucunu JSON olarak kaydet")
    parser.add_argument("--strict", action="store_true",
                        help="Ölçülebilen bir hedef tutmazsa 1 koduyla çık (CI için)")
    args = parser.parse_args()
    if not 0.0 < args.target <= 1.0:
        parser.error("--target 0'dan büyük ve en fazla 1 olmalı")
    if args.fps_target <= 0:
        parser.error("--fps-target pozitif olmalı")
    if len(args.pred) != len(args.gt):
        parser.error(f"--pred ({len(args.pred)} dosya) ve --gt ({len(args.gt)} dosya) aynı sayıda olmalı")

    preds = [_load_json(path) for path in args.pred]
    gts = [_load_json(path) for path in args.gt]
    videos = None
    if len(preds) > 1:
        videos = [dict(row, pred_file=pf, gt_file=gf)
                  for row, pf, gf in zip(per_video_accuracy(preds, gts), args.pred, args.gt)]
        print(f"{'video':<28}{'tahmin':>8}{'manuel':>8}{'hata':>7}{'doğruluk':>10}")
        for v in videos:
            name = os.path.basename(v["pred_file"])[:27]
            print(f"{name:<28}{v['pred']:>8}{v['gt']:>8}{v['error']:>+7}{_fmt(v['accuracy']):>10}")
        print(f"\n{len(preds)} videonun birleşik sayımı:")
    # Tek videoda özetler olduğu gibi kullanılır (processing_fps main.py'nin yazdığı değer kalır).
    pred = preds[0] if len(preds) == 1 else merge_summaries(preds)
    gt = gts[0] if len(gts) == 1 else merge_summaries(gts)

    result = compare_counts(pred, gt)
    print(f"{'sınıf':<12}{'tahmin':>8}{'manuel':>8}{'hata':>7}{'doğruluk':>10}")
    for cls, m in result["per_class"].items():
        print(f"{cls:<12}{m['pred']:>8}{m['gt']:>8}{m['error']:>+7}{_fmt(m['accuracy']):>10}")
    t = result["total"]
    print(f"{'TOPLAM':<12}{t['pred']:>8}{t['gt']:>8}{t['error']:>+7}{_fmt(t['accuracy']):>10}")
    print(f"Sınıf bazlı MAE: {result['class_mae']:.2f}")
    if result["per_direction"] is not None:
        print(f"\n{'yön':<12}{'tahmin':>8}{'manuel':>8}{'hata':>7}{'doğruluk':>10}")
        for direction, m in result["per_direction"].items():
            print(f"{direction:<12}{m['pred']:>8}{m['gt']:>8}{m['error']:>+7}{_fmt(m['accuracy']):>10}")
    if t["accuracy"] is not None:
        status = "TUTTU" if t["accuracy"] >= args.target else "TUTMADI"
        print(f"Hedef (>= {args.target * 100:.0f}%): {status}")
    speed = fps_status(pred, args.fps_target)
    if speed is not None:
        status = "TUTTU" if speed["met"] else "TUTMADI"
        print(f"İşleme hızı: {speed['fps']:.1f} FPS, hedef (>= {speed['target']:.0f} FPS): {status}")

    outcome = target_status(result, args.target, speed)
    if args.output_json:
        report = dict(result, fps=speed, target=args.target, videos=videos, **outcome)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Sonuç kaydedildi: {args.output_json}")
    if args.strict and outcome["failed"]:
        print(f"Tutmayan hedefler: {', '.join(outcome['failed'])}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
