"""TrafficVision çekirdek modülleri için birim testleri (YOLO/OpenCV gerektirmez)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from counter import LineCounter  # noqa: E402
from speed_estimator import (  # noqa: E402
    SpeedEstimator,
    SpeedingTracker,
    meters_per_pixel_from_reference,
    parse_calibration,
)
from tracker import CentroidTracker  # noqa: E402


def _det(cx, cy, size=20, cls="car"):
    h = size / 2
    return {"bbox": (cx - h, cy - h, cx + h, cy + h), "class": cls}


def test_speed_uses_given_timestamps():
    # 10 px/kare, 0.1 m/px, 10 FPS -> 1 m / 0.1 s = 10 m/s = 36 km/h
    est = SpeedEstimator(meters_per_pixel=0.1, history_len=5)
    for i in range(5):
        est.update(1, (0.0, i * 10.0), timestamp=i / 10.0)
    assert est.estimate_speed_kmh(1) == pytest.approx(36.0)


def test_speed_zero_with_single_point_or_unknown_id():
    est = SpeedEstimator()
    est.update(1, (0.0, 0.0), timestamp=0.0)
    assert est.estimate_speed_kmh(1) == 0.0
    assert est.estimate_speed_kmh(99) == 0.0


def test_speed_or_none_distinguishes_unknown_from_stationary():
    est = SpeedEstimator(meters_per_pixel=0.1)
    assert est.speed_or_none(99) is None
    est.update(1, (0.0, 0.0), timestamp=0.0)
    assert est.speed_or_none(1) is None          # tek nokta: hız bilinmiyor
    est.update(1, (0.0, 0.0), timestamp=0.5)
    assert est.speed_or_none(1) == 0.0           # iki nokta, hareket yok: gerçekten 0
    est.update(1, (0.0, 10.0), timestamp=1.0)
    assert est.speed_or_none(1) == pytest.approx(3.6)


def test_speed_or_none_requires_time_to_pass():
    est = SpeedEstimator()
    est.update(1, (0.0, 0.0), timestamp=1.0)
    est.update(1, (5.0, 0.0), timestamp=1.0)
    assert est.speed_or_none(1) is None


def test_speed_cleanup_removes_stale_ids():
    est = SpeedEstimator()
    est.update(1, (0, 0), timestamp=0.0)
    est.update(2, (0, 0), timestamp=0.0)
    est.cleanup(active_ids={1})
    assert set(est.track_history) == {1}


def test_tracker_keeps_same_id_for_moving_object():
    tracker = CentroidTracker(max_distance=50)
    first = tracker.update([_det(100, 100)])
    second = tracker.update([_det(110, 105)])
    assert list(first) == list(second) == [0]


def test_tracker_registers_far_detection_as_new_object():
    tracker = CentroidTracker(max_distance=50)
    tracker.update([_det(100, 100)])
    tracked = tracker.update([_det(100, 100), _det(400, 400)])
    assert set(tracked) == {0, 1}


def test_tracker_deregisters_after_max_disappeared():
    tracker = CentroidTracker(max_disappeared=2)
    tracker.update([_det(100, 100)])
    for _ in range(3):
        tracker.update([])
    assert tracker.objects == {}


def test_tracker_omits_unmatched_objects_from_frame_result():
    """Kaybolan nesne sonuçta olmamalı ve başka aracın bbox/sınıfını almamalı."""
    tracker = CentroidTracker(max_distance=50)
    tracker.update([_det(100, 100, cls="car"), _det(400, 400, cls="truck")])
    tracked = tracker.update([_det(105, 100, cls="car")])
    assert set(tracked) == {0}
    assert tracked[0]["class"] == "car"
    # Kaybolan nesne hâlâ takipte (max_disappeared dolmadı)
    assert set(tracker.objects) == {0, 1}


def test_tracker_returns_bbox_and_class_of_matched_detection():
    tracker = CentroidTracker(max_distance=50)
    tracker.update([_det(100, 100, cls="car"), _det(300, 100, cls="bus")])
    tracked = tracker.update([_det(310, 100, cls="bus"), _det(110, 100, cls="car")])
    assert tracked[0]["class"] == "car" and tracked[0]["centroid"] == (110.0, 100.0)
    assert tracked[1]["class"] == "bus" and tracked[1]["bbox"] == _det(310, 100)["bbox"]


def test_tracker_matches_close_vehicles_without_id_switch():
    # A (x=100) ve B (x=125) yan yana; ikisinin de en yakın tespiti x=112.
    # A onu alınca B, ikinci en yakın tespite (x=140, 15 px) eşlenmeli;
    # yeni bir ID (2) açılmamalı.
    tracker = CentroidTracker(max_distance=50)
    tracker.update([_det(100, 100), _det(125, 100)])
    tracked = tracker.update([_det(112, 100), _det(140, 100)])
    assert set(tracked) == {0, 1}
    assert tracked[0]["centroid"] == (112.0, 100.0)
    assert tracked[1]["centroid"] == (140.0, 100.0)
    assert tracker.next_id == 2


def test_tracker_ignores_pairs_beyond_max_distance():
    tracker = CentroidTracker(max_distance=20)
    tracker.update([_det(100, 100)])
    tracked = tracker.update([_det(150, 100)])
    assert set(tracked) == {1}
    assert tracker.disappeared[0] == 1


def test_counter_counts_each_object_once_per_crossing():
    counter = LineCounter(line_y=100)
    assert counter.update({1: {"centroid": (50, 90), "class": "car"}}) == 0
    assert counter.update({1: {"centroid": (50, 110), "class": "car"}}) == 1
    # Geri dönüş tekrar sayılmamalı
    assert counter.update({1: {"centroid": (50, 90), "class": "car"}}) == 0
    assert counter.summary() == {"total": 1, "by_class": {"car": 1}}


def test_counter_counts_both_directions_by_class():
    counter = LineCounter(line_y=100)
    counter.update({1: {"centroid": (0, 90), "class": "car"}, 2: {"centroid": (0, 120), "class": "bus"}})
    counter.update({1: {"centroid": (0, 105), "class": "car"}, 2: {"centroid": (0, 95), "class": "bus"}})
    assert counter.summary() == {"total": 2, "by_class": {"car": 1, "bus": 1}}


def test_counter_counts_crossings_by_direction():
    counter = LineCounter(line_y=100)
    counter.update({1: {"centroid": (0, 90), "class": "car"}, 2: {"centroid": (0, 120), "class": "bus"},
                    3: {"centroid": (0, 80), "class": "car"}})
    counter.update({1: {"centroid": (0, 105), "class": "car"}, 2: {"centroid": (0, 95), "class": "bus"},
                    3: {"centroid": (0, 100), "class": "car"}})  # 3 tam çizgiye değdi -> aşağı sayılır
    assert counter.count_by_direction == {"down": 2, "up": 1}
    summary = counter.summary(include_direction=True)
    assert summary["by_direction"] == {"down": 2, "up": 1}
    assert summary["total"] == sum(summary["by_direction"].values())
    assert "by_direction" not in counter.summary()


def test_counter_reports_crossings_of_current_frame_with_class():
    counter = LineCounter(line_y=100)
    counter.update({1: {"centroid": (0, 90), "class": "car"}, 2: {"centroid": (0, 90), "class": "truck"}})
    counter.update({1: {"centroid": (0, 110), "class": "car"}, 2: {"centroid": (0, 95), "class": "truck"}})
    assert counter.last_crossings == [(1, "car", "down")]
    counter.update({1: {"centroid": (0, 120), "class": "car"}, 2: {"centroid": (0, 105), "class": "truck"}})
    assert counter.last_crossings == [(2, "truck", "down")]
    counter.update({1: {"centroid": (0, 130), "class": "car"}, 2: {"centroid": (0, 115), "class": "truck"}})
    assert counter.last_crossings == []


def test_counter_cleanup_drops_stale_ids_but_keeps_counts():
    counter = LineCounter(line_y=100)
    counter.update({1: {"centroid": (0, 90), "class": "car"}, 2: {"centroid": (0, 50), "class": "bus"},
                    3: {"centroid": (0, 120), "class": "truck"}})
    counter.update({1: {"centroid": (0, 110), "class": "car"}, 2: {"centroid": (0, 60), "class": "bus"},
                    3: {"centroid": (0, 95), "class": "truck"}})
    before = counter.summary(include_direction=True)
    assert before["total"] == 2

    # 1 ve 3 takipten düştü; 2 kayıp ama hâlâ takipte.
    counter.cleanup(active_ids={2})
    assert set(counter.last_position) == {2}
    assert counter.counted_ids == set()
    assert counter.summary(include_direction=True) == before
    assert counter.total_count == 2

    # Takipte kalan nesnenin son konumu korunduğu için sonraki geçişi sayılır.
    assert counter.update({2: {"centroid": (0, 105), "class": "bus"}}) == 1
    assert counter.total_count == 3


def test_meters_per_pixel_from_reference_distance():
    # 3.5 m lane width spanning 70 px horizontally -> 0.05 m/px
    assert meters_per_pixel_from_reference((100, 200), (170, 200), 3.5) == pytest.approx(0.05)


def test_parse_calibration_matches_reference_helper():
    assert parse_calibration("0,0,30,40,10") == pytest.approx(0.2)  # 50 px -> 10 m


@pytest.mark.parametrize("value", ["1,2,3", "0,0,0,0,5", "0,0,10,0,-1", "a,b,c,d,e"])
def test_parse_calibration_rejects_bad_input(value):
    with pytest.raises(ValueError):
        parse_calibration(value)


def test_speeding_tracker_counts_only_measured_speeds_above_limit():
    tracker = SpeedingTracker(limit_kmh=50)
    flags = [tracker.add(s) for s in (30.0, 50.0, 72.5, None, 51.0)]
    assert flags == [False, False, True, False, True]  # tam sınırdaki hız ihlal değil
    summary = tracker.summary()
    assert summary["violations"] == 2
    assert summary["measured"] == 4
    assert summary["unmeasured"] == 1
    assert summary["violation_rate"] == pytest.approx(0.5)
    assert summary["max_speed_kmh"] == pytest.approx(72.5)


def test_speeding_tracker_empty_and_invalid_limit():
    summary = SpeedingTracker(limit_kmh=30).summary()
    assert summary["violation_rate"] is None and summary["max_speed_kmh"] is None
    with pytest.raises(ValueError):
        SpeedingTracker(limit_kmh=0)
