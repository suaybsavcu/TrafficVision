"""main.py argüman ayrıştırma testleri (YOLO / video gerektirmez)."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

pytest.importorskip("cv2")

import main  # noqa: E402


def test_defaults_use_nano_model_and_default_conf():
    args = main.parse_args([])
    assert args.model == "yolov8n.pt" == main.DEFAULT_MODEL
    assert args.conf == pytest.approx(main.DEFAULT_CONF)
    assert args.line_position == pytest.approx(0.6)


def test_model_and_conf_are_configurable():
    args = main.parse_args(["--model", "yolov8s.pt", "--conf", "0.25"])
    assert args.model == "yolov8s.pt"
    assert args.conf == pytest.approx(0.25)


@pytest.mark.parametrize("argv", [
    ["--conf", "0"],
    ["--conf", "1.5"],
    ["--line-position", "0"],
    ["--line-position", "1.2"],
    ["--meters-per-pixel", "-0.1"],
    ["--calibrate", "0,0,0,0,3.5"],
    ["--speed-limit", "0"],
    ["--speed-limit", "-30"],
    ["--max-distance", "0"],
    ["--max-disappeared", "-1"],
    ["--max-frames", "0"],
    ["--max-frames", "-5"],
    ["--interval-seconds", "0"],
    ["--interval-seconds", "-60"],
])
def test_invalid_arguments_exit_with_error(argv, capsys):
    with pytest.raises(SystemExit) as exc:
        main.parse_args(argv)
    assert exc.value.code == 2
    assert "error" in capsys.readouterr().err


def test_calibrate_overrides_meters_per_pixel():
    args = main.parse_args(["--calibrate", "100,200,170,200,3.5"])
    assert args.meters_per_pixel == pytest.approx(3.5 / 70)


def test_detector_rejects_invalid_conf_before_loading_yolo():
    from detector import VehicleDetector

    with pytest.raises(ValueError):
        VehicleDetector(conf=0.0)


def test_speed_limit_is_optional_and_configurable():
    assert main.parse_args([]).speed_limit is None
    assert main.parse_args(["--speed-limit", "50"]).speed_limit == pytest.approx(50.0)


def test_processing_stats_reports_mean_fps():
    assert main.processing_stats(300, 20.0) == {"elapsed_seconds": 20.0, "processing_fps": 15.0}


def test_processing_stats_is_none_without_frames_or_time():
    assert main.processing_stats(0, 5.0)["processing_fps"] is None
    assert main.processing_stats(10, 0.0)["processing_fps"] is None


def test_tracker_parameters_default_to_tracker_defaults_and_are_configurable():
    from tracker import CentroidTracker

    defaults = main.parse_args([])
    tracker = CentroidTracker()
    assert defaults.max_distance == pytest.approx(tracker.max_distance)
    assert defaults.max_disappeared == tracker.max_disappeared

    args = main.parse_args(["--max-distance", "150", "--max-disappeared", "25"])
    assert args.max_distance == pytest.approx(150.0)
    assert args.max_disappeared == 25


def test_classes_default_is_all_vehicle_classes():
    assert main.parse_args([]).class_ids is None


def test_classes_are_parsed_to_coco_ids():
    args = main.parse_args(["--classes", "Truck, bus,truck"])
    assert args.class_ids == [5, 7]


def test_unknown_class_is_rejected(capsys):
    with pytest.raises(SystemExit):
        main.parse_args(["--classes", "car,bicycle"])
    assert "bicycle" in capsys.readouterr().err


def test_detector_rejects_non_vehicle_class_ids_before_loading_yolo():
    from detector import VehicleDetector

    with pytest.raises(ValueError):
        VehicleDetector(classes=[0])
    with pytest.raises(ValueError):
        VehicleDetector(classes=[])
