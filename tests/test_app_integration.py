import numpy as np
import pytest

from jutsucam.app import JutsuCamApp
from jutsucam.config import Config
from jutsucam.state import JutsuState


def test_idle_is_passthrough():
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=np.full((120, 160, 3), 50, np.uint8)
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    out = app.process_frame(frame, 0, seal=False)
    assert np.array_equal(out, frame)
    assert app.segmenter is None


class _FakeSegmenter:
    def segment(self, frame, ts):
        return np.full(frame.shape[:2], 255, np.uint8)


def test_full_vanish_cycle():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_FakeSegmenter()
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    out = frame
    for t in range(0, 2600, 33):
        out = app.process_frame(frame, t, seal=True)
    assert app.state_machine.state == JutsuState.HIDDEN
    assert out.mean() < 120


def test_charging_reddens_frame_but_keeps_it_bright():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_FakeSegmenter()
    )
    frame = np.full((120, 160, 3), 120, np.uint8)
    out = None
    for t in range(0, 900, 33):
        out = app.process_frame(frame, t, seal=True)
    assert app.state_machine.state == JutsuState.CHARGING
    assert out is not None
    assert out[..., 2].mean() > frame[..., 2].mean()


def test_segmenter_is_lazy_loaded_only_when_effect_starts():
    plate = np.full((60, 80, 3), 40, np.uint8)
    app = JutsuCamApp(Config(), enable_vcam=False, plate=plate)
    frame = np.full((60, 80, 3), 180, np.uint8)
    for t in range(0, 300, 33):
        app.process_frame(frame, t, seal=False)
    assert app.segmenter is None
    for t in range(700, 1400, 33):
        app.process_frame(frame, t, seal=True)
    assert app.state_machine.state is JutsuState.CHARGING


def test_close_is_safe_without_resources():
    app = JutsuCamApp(Config(), enable_vcam=False, plate=np.zeros((8, 8, 3), np.uint8))
    app.close()


def test_missing_models_directory_raises_clear_error(tmp_path):
    cfg = Config()
    app = JutsuCamApp(
        cfg,
        enable_vcam=False,
        plate=np.zeros((16, 16, 3), np.uint8),
        segmenter=None,
    )
    app.model_dir = str(tmp_path)
    frame = np.full((16, 16, 3), 200, np.uint8)
    with pytest.raises(RuntimeError) as excinfo:
        for t in range(0, 1600, 33):
            app.process_frame(frame, t, seal=True)
    assert "model" in str(excinfo.value).lower()
