import numpy as np
import pytest

from jutsucam.cleanplate import (
    PlateRecorder,
    capture_cleanplate,
    load_cleanplate,
    person_fraction,
    save_cleanplate,
    scene_shifted,
)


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


def test_person_fraction_counts_person_pixels():
    mask = np.zeros((10, 10), np.uint8)
    mask[0:5, :] = 255
    assert person_fraction(mask) == 0.5


def test_person_fraction_accepts_channel_mask():
    mask = np.zeros((10, 10, 1), np.uint8)
    mask[0:3, :] = 255
    assert abs(person_fraction(mask) - 0.3) < 1e-9


def test_person_fraction_empty_mask_is_zero():
    assert person_fraction(np.zeros((4, 4), np.uint8)) == 0.0


def test_recorder_starts_waiting_without_plate():
    rec = PlateRecorder(3, 0.05)
    assert rec.status == "MENUNGGU"
    assert rec.plate() is None


def test_recorder_collects_clean_frames_until_done():
    rec = PlateRecorder(3, 0.05)
    frame = np.full((4, 4, 3), 50, np.uint8)
    assert rec.update(frame, 0.01) == "MEREKAM"
    assert rec.update(frame, 0.02) == "MEREKAM"
    assert rec.update(frame, 0.04) == "SELESAI"
    plate = rec.plate()
    assert plate is not None
    assert plate.shape == (4, 4, 3)


def test_recorder_resets_when_person_appears():
    rec = PlateRecorder(2, 0.05)
    frame = np.full((4, 4, 3), 50, np.uint8)
    rec.update(frame, 0.01)
    assert rec.update(frame, 0.30) == "MENUNGGU"
    assert rec.plate() is None
    assert rec.update(frame, 0.01) == "MEREKAM"


def test_recorder_never_records_above_threshold():
    rec = PlateRecorder(1, 0.05)
    dirty = np.full((4, 4, 3), 99, np.uint8)
    assert rec.update(dirty, 0.50) == "MENUNGGU"
    assert rec.plate() is None


def test_recorder_plate_is_median_of_recorded_frames():
    rec = PlateRecorder(3, 0.5)
    base = np.full((2, 2, 3), 100, np.uint8)
    outlier = np.full((2, 2, 3), 250, np.uint8)
    rec.update(base, 0.1)
    rec.update(base, 0.1)
    rec.update(outlier, 0.1)
    assert int(rec.plate()[0, 0, 0]) == 100
