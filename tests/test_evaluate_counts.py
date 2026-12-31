"""evaluate_counts.py için birim testleri."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluate_counts import (  # noqa: E402
    compare_counts, count_accuracy, fps_status, merge_summaries, per_video_accuracy, target_status,
)


def test_count_accuracy_basic_cases():
    assert count_accuracy(9, 10) == pytest.approx(0.9)
    assert count_accuracy(11, 10) == pytest.approx(0.9)
    assert count_accuracy(10, 10) == 1.0
    assert count_accuracy(30, 10) == 0.0  # clipped, never negative
    assert count_accuracy(3, 0) is None


def test_count_accuracy_rejects_negative_counts():
    with pytest.raises(ValueError):
        count_accuracy(-1, 5)


def test_compare_counts_handles_classes_missing_on_one_side():
    pred = {"total": 12, "by_class": {"car": 10, "motorcycle": 2}}
    gt = {"total": 13, "by_class": {"car": 11, "bus": 2}}
    r = compare_counts(pred, gt)
    assert set(r["per_class"]) == {"bus", "car", "motorcycle"}
    assert r["per_class"]["bus"] == {"pred": 0, "gt": 2, "error": -2, "accuracy": 0.0}
    assert r["per_class"]["motorcycle"]["accuracy"] is None
    assert r["total"]["error"] == -1
    assert r["total"]["accuracy"] == pytest.approx(12 / 13)
    assert r["class_mae"] == pytest.approx((2 + 1 + 2) / 3)


def test_compare_counts_infers_total_from_classes():
    r = compare_counts({"by_class": {"car": 4}}, {"by_class": {"car": 5}})
    assert r["total"]["pred"] == 4 and r["total"]["gt"] == 5


def test_cli_prints_target_status(tmp_path):
    pred, gt = tmp_path / "pred.json", tmp_path / "gt.json"
    pred.write_text(json.dumps({"total": 19, "by_class": {"car": 19}}))
    gt.write_text(json.dumps({"total": 20, "by_class": {"car": 20}}))
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "evaluate_counts.py"), "--pred", str(pred), "--gt", str(gt)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "TOPLAM" in out and "TUTTU" in out


def test_compare_counts_skips_direction_when_gt_has_none():
    r = compare_counts({"total": 3, "by_class": {"car": 3}, "by_direction": {"down": 2, "up": 1}},
                       {"total": 3, "by_class": {"car": 3}})
    assert r["per_direction"] is None


def test_compare_counts_evaluates_direction_when_gt_has_it():
    pred = {"total": 10, "by_class": {"car": 10}, "by_direction": {"down": 7, "up": 3}}
    gt = {"total": 10, "by_class": {"car": 10}, "by_direction": {"down": 6, "up": 4}}
    r = compare_counts(pred, gt)
    assert r["per_direction"]["down"] == {"pred": 7, "gt": 6, "error": 1, "accuracy": pytest.approx(5 / 6)}
    assert r["per_direction"]["up"]["error"] == -1
    assert r["per_direction"]["up"]["accuracy"] == pytest.approx(0.75)


def test_compare_counts_direction_missing_in_pred_counts_as_zero():
    r = compare_counts({"total": 0, "by_class": {}}, {"total": 2, "by_class": {"car": 2}, "by_direction": {"up": 2}})
    assert r["per_direction"]["up"] == {"pred": 0, "gt": 2, "error": -2, "accuracy": 0.0}


def test_cli_prints_direction_table(tmp_path):
    pred, gt = tmp_path / "pred.json", tmp_path / "gt.json"
    pred.write_text(json.dumps({"total": 5, "by_class": {"car": 5}, "by_direction": {"down": 3, "up": 2}}))
    gt.write_text(json.dumps({"total": 5, "by_class": {"car": 5}, "by_direction": {"down": 3, "up": 2}}))
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "evaluate_counts.py"), "--pred", str(pred), "--gt", str(gt)],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "yön" in out and "down" in out and "100.0%" in out


def test_fps_status_compares_with_target_and_skips_old_summaries():
    assert fps_status({"processing_fps": 18.2}, 15.0) == {"fps": 18.2, "target": 15.0, "met": True}
    assert fps_status({"processing_fps": 9.5}, 15.0)["met"] is False
    assert fps_status({"total": 3}, 15.0) is None
    assert fps_status({"processing_fps": None}, 15.0) is None


def test_cli_prints_fps_status(tmp_path):
    pred, gt = tmp_path / "pred.json", tmp_path / "gt.json"
    pred.write_text(json.dumps({"total": 5, "by_class": {"car": 5}, "processing_fps": 12.0}))
    gt.write_text(json.dumps({"total": 5, "by_class": {"car": 5}}))
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "evaluate_counts.py"), "--pred", str(pred), "--gt", str(gt),
         "--fps-target", "10"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "12.0 FPS" in out and ">= 10 FPS): TUTTU" in out


def test_target_status_reports_failed_and_unmeasurable_targets():
    result = compare_counts({"total": 8}, {"total": 10})
    out = target_status(result, 0.9, {"fps": 20.0, "target": 15.0, "met": True})
    assert out == {"targets": {"count_accuracy": False, "fps": True}, "failed": ["count_accuracy"]}
    unmeasured = target_status(compare_counts({"total": 3}, {"total": 0}), 0.9, None)
    assert unmeasured == {"targets": {"count_accuracy": None, "fps": None}, "failed": []}


def _run_cli(tmp_path, pred, gt, *extra):
    p, g = tmp_path / "pred.json", tmp_path / "gt.json"
    p.write_text(json.dumps(pred), encoding="utf-8")
    g.write_text(json.dumps(gt), encoding="utf-8")
    return subprocess.run(
        [sys.executable, os.path.join(ROOT, "evaluate_counts.py"), "--pred", str(p), "--gt", str(g), *extra],
        capture_output=True, text=True,
    )


def test_cli_strict_exits_nonzero_and_writes_json(tmp_path):
    out = tmp_path / "eval.json"
    proc = _run_cli(tmp_path, {"total": 8, "processing_fps": 30}, {"total": 10},
                    "--strict", "--output-json", str(out))
    assert proc.returncode == 1
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["failed"] == ["count_accuracy"]
    assert report["fps"]["met"] is True
    assert report["total"]["accuracy"] == pytest.approx(0.8)


def test_cli_strict_passes_when_targets_met(tmp_path):
    proc = _run_cli(tmp_path, {"total": 10}, {"total": 10}, "--strict")
    assert proc.returncode == 0


def test_cli_rejects_invalid_targets(tmp_path):
    assert _run_cli(tmp_path, {"total": 1}, {"total": 1}, "--target", "90").returncode == 2
    assert _run_cli(tmp_path, {"total": 1}, {"total": 1}, "--fps-target", "0").returncode == 2


def test_merge_summaries_sums_counts_and_weights_fps_by_frames():
    a = {"total": 10, "by_class": {"car": 8, "bus": 2}, "by_direction": {"down": 6, "up": 4},
         "frames": 300, "elapsed_seconds": 10.0}
    b = {"total": 5, "by_class": {"car": 4, "truck": 1}, "by_direction": {"down": 5},
         "frames": 100, "elapsed_seconds": 10.0}
    m = merge_summaries([a, b])
    assert m["total"] == 15
    assert m["by_class"] == {"car": 12, "bus": 2, "truck": 1}
    assert m["by_direction"] == {"down": 11, "up": 4}
    assert m["processing_fps"] == pytest.approx(20.0)  # 400 frames / 20 s, not mean(30, 10)


def test_merge_summaries_drops_direction_and_fps_when_one_video_lacks_them():
    m = merge_summaries([{"total": 3, "by_direction": {"up": 3}, "frames": 10, "elapsed_seconds": 1},
                         {"by_class": {"car": 2}}])
    assert m["total"] == 5
    assert "by_direction" not in m and "processing_fps" not in m
    with pytest.raises(ValueError):
        merge_summaries([])


def test_per_video_accuracy_and_length_check():
    rows = per_video_accuracy([{"total": 9}, {"total": 4}], [{"total": 10}, {"total": 5}])
    assert [r["accuracy"] for r in rows] == pytest.approx([0.9, 0.8])
    with pytest.raises(ValueError):
        per_video_accuracy([{"total": 1}], [])


def test_cli_evaluates_several_videos(tmp_path):
    files = {
        "v1.json": {"total": 9, "by_class": {"car": 9}},
        "v2.json": {"total": 12, "by_class": {"car": 10, "bus": 2}},
        "v1_gt.json": {"total": 10, "by_class": {"car": 10}},
        "v2_gt.json": {"total": 10, "by_class": {"car": 9, "bus": 1}},
    }
    for name, data in files.items():
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    out_json = tmp_path / "eval.json"
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "evaluate_counts.py"),
         "--pred", str(tmp_path / "v1.json"), str(tmp_path / "v2.json"),
         "--gt", str(tmp_path / "v1_gt.json"), str(tmp_path / "v2_gt.json"),
         "--output-json", str(out_json)],
        capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
    assert "2 videonun birleşik sayımı" in out.stdout
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["total"] == {"pred": 21, "gt": 20, "error": 1, "accuracy": pytest.approx(0.95)}
    assert [v["accuracy"] for v in report["videos"]] == pytest.approx([0.9, 0.8])


def test_cli_rejects_mismatched_pred_and_gt_counts(tmp_path):
    p = tmp_path / "p.json"
    p.write_text(json.dumps({"total": 1}), encoding="utf-8")
    out = subprocess.run(
        [sys.executable, os.path.join(ROOT, "evaluate_counts.py"), "--pred", str(p), str(p), "--gt", str(p)],
        capture_output=True, text=True,
    )
    assert out.returncode == 2
    assert "aynı sayıda" in out.stderr
