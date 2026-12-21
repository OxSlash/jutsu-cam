import numpy as np
import pytest

from jutsucam.cleanplate import scene_shifted, save_cleanplate, load_cleanplate
from jutsucam.cleanplate import capture_cleanplate, is_clean_plate_valid


def test_scene_shifted_detects_brightness_change():
    plate = np.full((10, 10, 3), 100, np.uint8)
    frame = np.full((10, 10, 3), 180, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    assert scene_shifted(plate, frame, mask, 12.0) is True


def test_scene_stable():
    plate = np.full((10, 10, 3), 100, np.uint8)
    frame = np.full((10, 10, 3), 102, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    assert scene_shifted(plate, frame, mask, 12.0) is False


def test_cleanplate_roundtrip(tmp_path):
    p = str(tmp_path / "cp.npy")
    plate = np.random.randint(0, 255, (8, 8, 3), dtype=np.uint8)
    save_cleanplate(plate, p)
    loaded = load_cleanplate(p)
    assert np.array_equal(loaded, plate)
    assert load_cleanplate(str(tmp_path / "missing.npy")) is None


class _FakeSegmenter:
    def __init__(self, mask):
        self._mask = mask
    def segment(self, frame, ts):
        return self._mask


def test_cleanplate_rejected_when_person_in_frame():
    from jutsucam.cleanplate import is_clean_plate_valid
    frame = np.full((10, 10, 3), 100, np.uint8)
    occupied = np.full((10, 10), 255, np.uint8)
    empty = np.zeros((10, 10), np.uint8)
    assert is_clean_plate_valid(frame, _FakeSegmenter(occupied), 0) is False
    assert is_clean_plate_valid(frame, _FakeSegmenter(empty), 0) is True


def test_capture_cleanplate_median_picks_majority_value():
    base = np.full((6, 6, 3), 100, np.uint8)
    outlier = np.full((6, 6, 3), 250, np.uint8)
    plate = capture_cleanplate([base, base, outlier])
    assert plate.dtype == np.uint8
    assert plate.shape == (6, 6, 3)
    assert int(plate[0, 0, 0]) == 100


def test_capture_cleanplate_accepts_tuple_of_frames():
    frames = tuple(np.full((5, 5, 3), 40 + i, np.uint8) for i in range(3))
    plate = capture_cleanplate(frames)
    assert int(plate[2, 2, 1]) == 41


def test_capture_cleanplate_rejects_empty_frame_list():
    with pytest.raises(ValueError):
        capture_cleanplate([])


def test_scene_shifted_returns_false_when_all_pixels_are_person():
    plate = np.full((8, 8, 3), 90, np.uint8)
    frame = np.full((8, 8, 3), 220, np.uint8)
    mask = np.full((8, 8), 255, np.uint8)
    assert scene_shifted(plate, frame, mask, 0.0) is False


def test_scene_shifted_threshold_is_strict():
    plate = np.full((10, 10, 3), 100, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    frame_at_threshold = np.full((10, 10, 3), 112, np.uint8)
    frame_above_threshold = np.full((10, 10, 3), 113, np.uint8)
    assert scene_shifted(plate, frame_at_threshold, mask, 12.0) is False
    assert scene_shifted(plate, frame_above_threshold, mask, 12.0) is True


def test_scene_shifted_ignores_change_inside_person_region():
    plate = np.full((10, 10, 3), 100, np.uint8)
    frame = np.full((10, 10, 3), 100, np.uint8)
    frame[0:4, :] = 250
    mask = np.zeros((10, 10), np.uint8)
    mask[0:4, :] = 255
    assert scene_shifted(plate, frame, mask, 12.0) is False


def test_save_cleanplate_accepts_plate_first_argument_order(tmp_path):
    p = str(tmp_path / "cp.npy")
    plate = np.full((4, 4, 3), 77, np.uint8)
    save_cleanplate(plate, p)
    assert np.array_equal(load_cleanplate(p), plate)


def test_load_cleanplate_returns_uint8_array(tmp_path):
    p = str(tmp_path / "cp.npy")
    plate = np.full((3, 7, 3), 200, np.uint8)
    save_cleanplate(plate, p)
    loaded = load_cleanplate(p)
    assert loaded.dtype == np.uint8
    assert loaded.shape == (3, 7, 3)


def test_is_clean_plate_valid_boundary_around_fraction_limit():
    frame = np.full((10, 10, 3), 100, np.uint8)
    mostly_empty = np.zeros((10, 10), np.uint8)
    mostly_empty[0, :4] = 255
    slightly_occupied = np.zeros((10, 10), np.uint8)
    slightly_occupied[0, :6] = 255
    assert is_clean_plate_valid(frame, _FakeSegmenter(mostly_empty), 5) is True
    assert is_clean_plate_valid(frame, _FakeSegmenter(slightly_occupied), 5) is False


def test_is_clean_plate_valid_passes_now_ms_to_segmenter():
    seen = {}

    class _RecordingSegmenter:
        def segment(self, frame, ts):
            seen["ts"] = ts
            return np.zeros((4, 4), np.uint8)

    frame = np.full((4, 4, 3), 100, np.uint8)
    assert is_clean_plate_valid(frame, _RecordingSegmenter(), 12345) is True
    assert seen["ts"] == 12345


def test_is_clean_plate_valid_handles_channel_mask():
    frame = np.full((5, 5, 3), 100, np.uint8)
    mask = np.zeros((5, 5, 1), np.uint8)
    assert is_clean_plate_valid(frame, _FakeSegmenter(mask), 0) is True
