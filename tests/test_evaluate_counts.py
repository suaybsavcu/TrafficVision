"""evaluate_counts.py için birim testleri."""
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluate_counts import compare_counts, count_accuracy  # noqa: E402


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
