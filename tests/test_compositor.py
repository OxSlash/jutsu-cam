import numpy as np

from jutsucam.compositor import Compositor


def test_dissolve_zero_is_original():
    frame = np.full((10, 10, 3), 200, np.uint8)
    plate = np.full((10, 10, 3), 50, np.uint8)
    mask = np.full((10, 10), 255, np.uint8)
    c = Compositor(plate)
    out = c.compose(frame, mask, 0.0)
    assert np.array_equal(out, frame)


def test_dissolve_one_removes_person_area():
    frame = np.full((10, 10, 3), 200, np.uint8)
    plate = np.full((10, 10, 3), 50, np.uint8)
    mask = np.full((10, 10), 255, np.uint8)
    c = Compositor(plate)
    out = c.compose(frame, mask, 1.0)
    assert out.mean() < 80


def test_non_person_area_stays_live():
    frame = np.full((10, 10, 3), 200, np.uint8)
    plate = np.full((10, 10, 3), 50, np.uint8)
    mask = np.zeros((10, 10), np.uint8)
    c = Compositor(plate)
    out = c.compose(frame, mask, 1.0)
    assert np.array_equal(out, frame)


def test_hidden_frame_replaces_person_pixels_with_plate():
    frame = np.full((20, 20, 3), 200, np.uint8)
    plate = np.full((20, 20, 3), 50, np.uint8)
    mask = np.zeros((20, 20), np.uint8)
    mask[5:15, 5:15] = 255
    c = Compositor(plate)
    out = c.hidden_frame(frame, plate, mask)
    assert out[10, 10].mean() < 70
    assert int(out[0, 0, 0]) == 200


def test_hidden_frame_without_person_is_unchanged():
    frame = np.full((12, 12, 3), 180, np.uint8)
    plate = np.full((12, 12, 3), 40, np.uint8)
    mask = np.zeros((12, 12), np.uint8)
    c = Compositor(plate)
    out = c.hidden_frame(frame, plate, mask)
    assert np.array_equal(out, frame)


def test_compose_does_not_mutate_inputs():
    frame = np.full((16, 16, 3), 210, np.uint8)
    plate = np.full((16, 16, 3), 60, np.uint8)
    mask = np.full((16, 16), 255, np.uint8)
    frame_before = frame.copy()
    plate_before = plate.copy()
    mask_before = mask.copy()
    c = Compositor(plate)
    c.compose(frame, mask, 0.5)
    c.hidden_frame(frame, plate, mask)
    assert np.array_equal(frame, frame_before)
    assert np.array_equal(plate, plate_before)
    assert np.array_equal(mask, mask_before)


def test_compose_dissolve_half_is_between_frame_and_plate():
    frame = np.full((16, 16, 3), 200, np.uint8)
    plate = np.full((16, 16, 3), 60, np.uint8)
    mask = np.full((16, 16), 255, np.uint8)
    c = Compositor(plate)
    out = c.compose(frame, mask, 0.5)
    center = float(out[8, 8].mean())
    assert 90.0 < center < 170.0


def test_compose_accepts_channel_mask():
    frame = np.full((12, 12, 3), 200, np.uint8)
    plate = np.full((12, 12, 3), 50, np.uint8)
    mask = np.full((12, 12, 1), 255, np.uint8)
    c = Compositor(plate)
    out = c.compose(frame, mask, 1.0)
    assert out.mean() < 80


def test_compose_resizes_mask_to_frame_size():
    frame = np.full((40, 60, 3), 200, np.uint8)
    plate = np.full((40, 60, 3), 50, np.uint8)
    mask = np.full((20, 30), 255, np.uint8)
    c = Compositor(plate)
    out = c.compose(frame, mask, 1.0)
    assert out.mean() < 80
