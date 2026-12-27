"""main.main() uçtan uca: kamera ve YOLO taklit edilir."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main  # noqa: E402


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
