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


def test_calibration_rejection_message_includes_fraction():
    app = JutsuCamApp(Config(), enable_vcam=False)
    msg = app._rejection_message(0.173)
    assert "17.3%" in msg
    assert "5.0%" in msg


def test_calibration_rejection_message_mentions_threshold_knob():
    app = JutsuCamApp(Config(), enable_vcam=False)
    msg = app._rejection_message(0.173)
    assert "person_fraction_max" in msg


def test_recorder_uses_config_thresholds():
    app = JutsuCamApp(Config(), enable_vcam=False)
    assert app._recorder.required_frames == Config().calibration_frames
    assert app._recorder.fraction_max == Config().person_fraction_max


class _MonotonicSegmenter:
    def __init__(self):
        self.last = -1
        self.calls = 0

    def segment(self, frame, ts):
        self.calls += 1
        if ts <= self.last:
            raise ValueError("Input timestamp must be monotonically increasing.")
        self.last = ts
        return np.full(frame.shape[:2], 255, np.uint8)


def test_segment_timestamps_stay_monotonic_after_calibration():
    seg = _MonotonicSegmenter()
    app = JutsuCamApp(
        Config(),
        enable_vcam=False,
        plate=np.full((60, 80, 3), 40, np.uint8),
        segmenter=seg,
    )
    frame = np.full((60, 80, 3), 180, np.uint8)
    app._segment_timestamp(999999)
    app._mask_for(frame, 0)
    app._mask_for(frame, 33)
    assert seg.calls == 2


def test_segment_timestamps_stay_monotonic_for_duplicate_now_ms():
    seg = _MonotonicSegmenter()
    app = JutsuCamApp(
        Config(),
        enable_vcam=False,
        plate=np.full((60, 80, 3), 40, np.uint8),
        segmenter=seg,
    )
    frame = np.full((60, 80, 3), 180, np.uint8)
    app._mask_for(frame, 0)
    app._mask_for(frame, 0)
    assert seg.calls == 2


def test_crows_spawn_on_vanish():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_FakeSegmenter()
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    for t in range(0, 1800, 33):
        app.process_frame(frame, t, seal=True)
    assert app._crows is not None
    assert app._crows.particle_count > 0


def test_leftover_particles_finish_fading_in_normal():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_FakeSegmenter()
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    for t in range(0, 1800, 33):
        app.process_frame(frame, t, seal=True)
    assert app._crows is not None
    assert app._crows.particle_count > 0
    app.state_machine.force_normal(1800)
    before = [(c.x, c.y) for c in app._crows.particles]
    app.process_frame(frame, 1833, seal=False)
    after = [(c.x, c.y) for c in app._crows.particles]
    assert after != before
    for t in range(1900, 4000, 33):
        app.process_frame(frame, t, seal=False)
    assert app._crows.particle_count == 0
    assert app._feathers.particle_count == 0


def test_appearing_renders_and_updates_crows():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_FakeSegmenter()
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    for t in range(0, 2600, 33):
        app.process_frame(frame, t, seal=True)
    assert app.state_machine.state == JutsuState.HIDDEN
    app.process_frame(frame, 2633, seal=False)
    appearing_at = None
    for t in range(2700, 4200, 33):
        app.process_frame(frame, t, seal=True)
        if app.state_machine.state == JutsuState.APPEARING:
            appearing_at = t
            break
    assert appearing_at is not None
    assert app._crows is not None
    before = [(c.x, c.y) for c in app._crows.particles]
    app.process_frame(frame, appearing_at + 33, seal=True)
    after = [(c.x, c.y) for c in app._crows.particles]
    assert after != before


def test_appearing_spawns_fresh_crows():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_FakeSegmenter()
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    for t in range(0, 2600, 33):
        app.process_frame(frame, t, seal=True)
    app.process_frame(frame, 2633, seal=False)
    for t in range(2700, 4200, 33):
        app.process_frame(frame, t, seal=True)
        if app.state_machine.state == JutsuState.APPEARING:
            break
    assert app.state_machine.state == JutsuState.APPEARING
    assert app._crows.particle_count > 0


def test_appearing_crows_fly_inward():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_FakeSegmenter()
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    for t in range(0, 2600, 33):
        app.process_frame(frame, t, seal=True)
    app.process_frame(frame, 2633, seal=False)
    for t in range(2700, 4200, 33):
        app.process_frame(frame, t, seal=True)
        if app.state_machine.state == JutsuState.APPEARING:
            break
    center_x = frame.shape[1] * 0.5
    center_y = frame.shape[0] * 0.5
    inward = 0
    for crow in app._crows.particles:
        toward_x = center_x - crow.x
        toward_y = center_y - crow.y
        if crow.vx * toward_x + crow.vy * toward_y > 0:
            inward += 1
    assert inward > len(app._crows.particles) * 0.6


class _HalfSegmenter:
    def segment(self, frame, ts):
        mask = np.zeros(frame.shape[:2], np.uint8)
        h, w = frame.shape[:2]
        mask[int(h * 0.2) : int(h * 0.85), int(w * 0.3) : int(w * 0.7)] = 255
        return mask


def test_hidden_is_not_cancelled_by_default_scene_threshold():
    plate = np.full((120, 160, 3), 50, np.uint8)
    app = JutsuCamApp(
        Config(), enable_vcam=False, plate=plate, segmenter=_HalfSegmenter()
    )
    frame = np.full((120, 160, 3), 200, np.uint8)
    for t in range(0, 4000, 33):
        app.process_frame(frame, t, seal=True)
    assert app.state_machine.state == JutsuState.HIDDEN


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
