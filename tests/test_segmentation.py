import numpy as np

from jutsucam.segmentation import MaskSmoother, downscale_mask, person_from_category


def test_person_from_category_inverts_background_mask():
    category = np.full((6, 8), 255, np.uint8)
    category[1:4, 2:6] = 0
    out = person_from_category(category)
    assert out.shape == (6, 8)
    assert out.dtype == np.uint8
    assert int(out[2, 3]) == 255
    assert int(out[0, 0]) == 0


def test_person_from_category_thresholds_at_128():
    category = np.array([[0, 64, 127, 128, 200, 255]] * 4, np.uint8)
    out = person_from_category(category)
    assert out[0, 0] == 255 and out[0, 1] == 255 and out[0, 2] == 255
    assert out[0, 3] == 0 and out[0, 4] == 0 and out[0, 5] == 0


def test_person_from_category_handles_channel_dim():
    category = np.zeros((6, 8, 1), np.uint8)
    out = person_from_category(category)
    assert out.shape == (6, 8)
    assert int(out.max()) == 255


def test_smoother_reduces_flicker():
    s = MaskSmoother(ema_alpha=0.5)
    a = np.zeros((10, 10), np.uint8)
    b = np.full((10, 10), 255, np.uint8)
    out1 = s.update(a)
    out2 = s.update(b)
    assert out1.mean() == 0
    assert 100 < out2.mean() < 200


def test_downscale_mask_shape():
    m = np.full((720, 1280), 255, np.uint8)
    out = downscale_mask(m, 640, 360)
    assert out.shape == (360, 640)
    assert out.dtype == np.uint8


def test_downscale_mask_upscale():
    m = np.zeros((10, 10), np.uint8)
    out = downscale_mask(m, 40, 20)
    assert out.shape == (20, 40)
    assert out.dtype == np.uint8


def test_downscale_mask_preserves_full_person_values():
    m = np.full((30, 50), 255, np.uint8)
    out = downscale_mask(m, 25, 15)
    assert int(out.min()) == 255 and int(out.max()) == 255


def test_smoother_alpha_one_returns_input_unchanged():
    s = MaskSmoother(ema_alpha=1.0)
    a = np.zeros((8, 12), np.uint8)
    b = np.full((8, 12), 255, np.uint8)
    assert np.array_equal(s.update(a), a)
    assert np.array_equal(s.update(b), b)


def test_smoother_alpha_zero_freezes_at_first_mask():
    s = MaskSmoother(ema_alpha=0.0)
    a = np.full((6, 6), 255, np.uint8)
    b = np.zeros((6, 6), np.uint8)
    assert np.array_equal(s.update(a), a)
    assert np.array_equal(s.update(b), a)


def test_smoother_blends_halfway_at_alpha_point_five():
    s = MaskSmoother(ema_alpha=0.5)
    s.update(np.zeros((10, 10), np.uint8))
    out = s.update(np.full((10, 10), 255, np.uint8))
    assert 120 < out.mean() < 135


def test_smoother_converges_to_steady_input():
    s = MaskSmoother(ema_alpha=0.5)
    steady = np.full((10, 10), 255, np.uint8)
    s.update(np.zeros((10, 10), np.uint8))
    for _ in range(12):
        out = s.update(steady)
    assert np.isclose(out.mean(), 255.0)


def test_smoother_output_shape_and_dtype():
    s = MaskSmoother()
    out = s.update(np.zeros((480, 640), np.uint8))
    assert out.shape == (480, 640)
    assert out.dtype == np.uint8


def test_morphological_open_removes_isolated_noise():
    s = MaskSmoother(ema_alpha=1.0)
    mask = np.zeros((40, 40), np.uint8)
    mask[10:30, 10:30] = 255
    mask[2, 2] = 255
    mask[35, 37] = 255
    mask[20, 38] = 255
    out = s.update(mask)
    assert out[2, 2] == 0
    assert out[35, 37] == 0
    assert out[20, 38] == 0
    assert out[20, 20] == 255
