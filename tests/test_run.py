"""main.main() uçtan uca: kamera ve YOLO taklit edilir."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402

REAL_CAPTURE = main.cv2.VideoCapture  # the fixture replaces it; keep the real one to read the saved video


@pytest.fixture
def run(monkeypatch, tmp_path):
    """run(events, *args): events'teki her öğe bir kare; istisna ise okurken fırlatılır."""
    released = []

    def _run(events, *args):
        class Capture:
            def __init__(self, _): self.events = iter(events)
            def isOpened(self): return True
            def get(self, _): return 100.0
            def release(self): released.append(True)

            def read(self):
                event = next(self.events, None)
                if isinstance(event, BaseException):
                    raise event
                return event is not None, event

        class Detector:
            def __init__(self, **_): self.y = 0

            def detect(self, _):
                self.y += 40
                return [{"bbox": (10, self.y - 10, 30, self.y + 10), "class": "car"}]

        monkeypatch.setattr(main.cv2, "VideoCapture", Capture)
        monkeypatch.setattr(main.cv2, "destroyAllWindows", lambda: None)
        monkeypatch.setattr(main, "VehicleDetector", Detector)
        summary = tmp_path / "sonuclar" / "ozet.json"
        main.main(["--source", "video.mp4", "--db", str(tmp_path / "t.db"), "--summary-json", str(summary), *args])
        assert released
        return json.loads(summary.read_text(encoding="utf-8"))

    return _run


FRAME = np.zeros((100, 100, 3), np.uint8)


def test_summary_is_written_into_a_new_folder(run):
    summary = run([FRAME] * 3)
    assert summary["frames"] == 3
    assert summary["total"] == 1 and summary["by_direction"] == {"down": 1, "up": 0}


def test_ctrl_c_still_writes_the_summary(run):
    summary = run([FRAME, FRAME, KeyboardInterrupt()])
    assert summary["frames"] == 2 and summary["total"] == 1


def test_max_frames_stops_early_and_is_recorded(run):
    summary = run([FRAME] * 10, "--max-frames", "4")
    assert summary["frames"] == 4 and summary["max_frames"] == 4


def test_without_max_frames_the_whole_video_is_processed(run):
    summary = run([FRAME] * 5)
    assert summary["frames"] == 5 and summary["max_frames"] is None


def test_save_video_writes_every_processed_frame(run, tmp_path):
    out = tmp_path / "videolar" / "isaretli.mp4"
    run([FRAME] * 5, "--save-video", str(out))
    cap = REAL_CAPTURE(str(out))
    frames = 0
    while cap.read()[0]:
        frames += 1
    cap.release()
    assert frames == 5


def test_draw_overlay_marks_the_count_line():
    frame = np.zeros((100, 100, 3), np.uint8)
    counter = main.LineCounter(line_y=60)
    main.draw_overlay(frame, {}, counter, main.SpeedEstimator(meters_per_pixel=0.05), None, line_y=60)
    assert (frame[60, 50] == (0, 255, 0)).all()


def test_summary_reports_video_seconds_and_hourly_flow(run):
    # Fake capture reports 100 FPS: 3 frames = 0.03 s of video with 1 crossing.
    summary = run([FRAME] * 3)
    assert summary["video_seconds"] == 0.03
    assert summary["flow_per_hour"] == 120000.0


def test_traffic_flow_scales_to_vehicles_per_hour():
    assert main.traffic_flow(25, 30 * 60 * 5, 30.0) == {"video_seconds": 300.0, "flow_per_hour": 300.0}


def test_traffic_flow_is_unknown_without_video_fps_or_frames():
    assert main.traffic_flow(5, 100, 0.0) == {"video_seconds": None, "flow_per_hour": None}
    assert main.traffic_flow(0, 0, 30.0) == {"video_seconds": None, "flow_per_hour": None}


def test_summary_records_selected_classes(run):
    assert run([FRAME] * 3)["classes"] is None
    assert run([FRAME] * 3, "--classes", "truck,car")["classes"] == ["car", "truck"]


def test_count_intervals_bins_crossings_and_finds_the_peak():
    result = main.count_intervals([5.0, 61.0, 70.0, 119.0, 130.0], 60, 150.0)
    assert [i["total"] for i in result["intervals"]] == [1, 3, 1]
    assert result["intervals"][2] == {"start_s": 120, "end_s": 150.0, "total": 1, "flow_per_hour": 120.0}
    assert result["peak"]["start_s"] == 60 and result["peak"]["flow_per_hour"] == 180.0


def test_count_intervals_keeps_empty_intervals_and_no_peak_without_crossings():
    result = main.count_intervals([], 10, 25.0)
    assert [i["total"] for i in result["intervals"]] == [0, 0, 0]
    assert result["peak"] is None


def test_count_intervals_rejects_non_positive_interval():
    with pytest.raises(ValueError):
        main.count_intervals([1.0], 0, 10.0)


def test_summary_includes_time_series_only_when_requested(run):
    assert "time_series" not in run([FRAME] * 3)
    # 100 FPS fake video: the car crosses the line (y=60) on frame 1 -> 0.01 s.
    series = run([FRAME] * 3, "--interval-seconds", "0.02")["time_series"]
    assert [i["total"] for i in series["intervals"]] == [1, 0]
    assert series["peak"]["start_s"] == 0
