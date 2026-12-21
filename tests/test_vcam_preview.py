import numpy as np

from jutsucam.preview import render_preview


def test_preview_draws_without_mutating_input():
    frame = np.full((240, 320, 3), 30, np.uint8)
    out = render_preview(frame, "NORMAL", 0.0, 30.0, "ESC = batal")
    assert out.shape == frame.shape
    assert frame.mean() == 30


def test_preview_changes_pixels():
    frame = np.full((240, 320, 3), 30, np.uint8)
    out = render_preview(frame, "CHARGING", 0.5, 30.0)
    assert not np.array_equal(out, frame)


def test_vcam_missing_device_raises_clear_error(monkeypatch):
    import pyvirtualcam

    from jutsucam import vcam

    def _boom(*a, **kw):
        raise RuntimeError("no backend")

    monkeypatch.setattr(pyvirtualcam, "Camera", _boom)
    try:
        vcam.VirtualCam(640, 360, 30)
        assert False, "harus raise"
    except RuntimeError as e:
        assert "OBS" in str(e)


def test_vcam_sends_and_closes_with_fake_camera(monkeypatch):
    import pyvirtualcam

    from jutsucam import vcam

    sent = []

    class _FakeCamera:
        device = "OBS Virtual Camera"

        def __init__(self, width, height, fps, fmt=None):
            self.width = width
            self.height = height
            self.fps = fps
            self.fmt = fmt
            self.closed = False

        def send(self, frame):
            sent.append(frame)

        def sleep_until_next_frame(self):
            pass

        def close(self):
            self.closed = True

    monkeypatch.setattr(pyvirtualcam, "Camera", _FakeCamera)
    frame = np.zeros((360, 640, 3), np.uint8)
    with vcam.VirtualCam(640, 360, 30) as cam:
        cam.send(frame)
        cam.sleep_until_next_frame()
        assert cam.device == "OBS Virtual Camera"
    assert len(sent) == 1
    assert sent[0] is frame


def test_hotkey_parse_standard_combo():
    from jutsucam.hotkey import parse_hotkey

    parsed = parse_hotkey("ctrl+shift+j")
    assert parsed is not None
    mods, vk = parsed
    assert mods == 0x0002 | 0x0004
    assert vk == ord("J")


def test_hotkey_parse_rejects_garbage():
    from jutsucam.hotkey import parse_hotkey

    assert parse_hotkey("") is None
    assert parse_hotkey("ctrl+shift+") is None
    assert parse_hotkey("hyper+j") is None
    assert parse_hotkey("ctrl+shift") is None


def test_render_calibration_view_draws_without_mutating():
    from jutsucam.preview import render_calibration_view

    frame = np.full((240, 320, 3), 30, np.uint8)
    out = render_calibration_view(frame, 0.173, "MEREKAM")
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)
    assert frame.mean() == 30


def test_show_calibration_uses_calibration_window(monkeypatch):
    import cv2

    from jutsucam import preview

    seen = {}
    monkeypatch.setattr(cv2, "imshow", lambda name, img: seen.setdefault("name", name))
    monkeypatch.setattr(cv2, "waitKey", lambda ms: 88)
    assert preview.show_calibration(np.zeros((4, 4, 3), np.uint8)) == 88
    assert seen["name"] == preview.CALIBRATION_WINDOW_NAME


def test_close_calibration_swallows_missing_window(monkeypatch):
    import cv2

    from jutsucam import preview

    def _boom(name):
        raise cv2.error("no window")

    monkeypatch.setattr(cv2, "destroyWindow", _boom)
    preview.close_calibration()


def test_render_landmark_debug_does_not_mutate_and_draws():
    from jutsucam.preview import render_landmark_debug

    frame = np.full((240, 320, 3), 30, np.uint8)
    hand = [(0.5, 0.5, 0.0)] * 21
    out = render_landmark_debug(frame, [hand], True)
    assert out.shape == frame.shape
    assert frame.mean() == 30
    assert not np.array_equal(out, frame)


def test_render_landmark_debug_handles_no_hands():
    from jutsucam.preview import render_landmark_debug

    frame = np.full((120, 160, 3), 30, np.uint8)
    out = render_landmark_debug(frame, [], False)
    assert not np.array_equal(out, frame)
