import numpy as np

from jutsucam.effects.base import Effect, Jutsu, JutsuRegistry
from jutsucam.effects.charge import render_charge_flick
from jutsucam.effects.feathers import FeatherSystem


def test_spawn_from_mask_creates_particles():
    fs = FeatherSystem(count=50, size_min=4, size_max=8, width=100, height=100, seed=1)
    mask = np.zeros((100, 100), np.uint8)
    mask[40:60, 40:60] = 255
    fs.spawn_from_mask(mask)
    assert fs.particle_count == 50


def test_particles_fall_and_expire():
    fs = FeatherSystem(count=10, size_min=4, size_max=8, width=100, height=100, seed=1)
    mask = np.zeros((100, 100), np.uint8)
    mask[10:20, 10:20] = 255
    fs.spawn_from_mask(mask)
    ys_before = [p.y for p in fs.particles]
    for _ in range(60):
        fs.update(16)
    ys_after = [p.y for p in fs.particles]
    assert all(y2 > y1 for y1, y2 in zip(ys_before, ys_after)) or fs.particle_count == 0
    for _ in range(600):
        fs.update(16)
    assert fs.particle_count == 0


def test_render_charge_flick_reddens_frame():
    frame = np.full((20, 20, 3), 100, np.uint8)
    out = render_charge_flick(frame, 1.0)
    assert out[..., 2].mean() > frame[..., 2].mean()


def test_spawn_from_mask_respects_explicit_count():
    fs = FeatherSystem(count=50, size_min=4, size_max=8, width=100, height=100, seed=1)
    mask = np.zeros((100, 100), np.uint8)
    mask[40:60, 40:60] = 255
    fs.spawn_from_mask(mask, count=7)
    assert fs.particle_count == 7


def test_feathers_spawn_to_mask_rise_upward():
    fs = FeatherSystem(count=20, size_min=4, size_max=8, width=200, height=200, seed=2)
    mask = np.zeros((200, 200), np.uint8)
    mask[90:110, 90:110] = 255
    fs.spawn_to_mask(mask)
    assert fs.particle_count == 20
    before = [p.y for p in fs.particles]
    for _ in range(10):
        fs.update(16)
    after = [p.y for p in fs.particles]
    assert after
    assert sum(after) / len(after) < sum(before) / len(before)


def test_spawned_particles_start_upward_inside_mask():
    fs = FeatherSystem(count=30, size_min=6, size_max=14, width=200, height=200, seed=5)
    mask = np.zeros((200, 200), np.uint8)
    mask[100:140, 80:120] = 255
    fs.spawn_from_mask(mask)
    assert fs.particle_count == 30
    for p in fs.particles:
        assert p.vy < 0
        assert 80 <= p.x < 120
        assert 100 <= p.y < 140


def test_spawn_from_mask_without_person_pixels_spawns_nothing():
    fs = FeatherSystem(count=10, size_min=4, size_max=8, width=64, height=64, seed=1)
    fs.spawn_from_mask(np.zeros((64, 64), np.uint8))
    assert fs.particle_count == 0


def test_alpha_reaches_zero_even_without_leaving_frame():
    fs = FeatherSystem(count=5, size_min=4, size_max=8, width=100, height=2000, seed=3)
    mask = np.zeros((2000, 100), np.uint8)
    mask[10:20, 40:60] = 255
    fs.spawn_from_mask(mask)
    for _ in range(400):
        fs.update(16)
    assert fs.particle_count == 0


def test_render_does_not_mutate_input_frame():
    fs = FeatherSystem(count=20, size_min=6, size_max=14, width=120, height=120, seed=2)
    mask = np.zeros((120, 120), np.uint8)
    mask[50:70, 40:80] = 255
    fs.spawn_from_mask(mask)
    fs.update(16)
    frame = np.full((120, 120, 3), 200, np.uint8)
    original = frame.copy()
    out = fs.render(frame)
    assert np.array_equal(frame, original)
    assert out is not frame
    assert not np.array_equal(out, frame)


def test_feather_render_is_elongated():
    fs = FeatherSystem(count=1, size_min=40, size_max=40, width=120, height=120, seed=1)
    mask = np.zeros((120, 120), np.uint8)
    mask[60:61, 60:61] = 255
    fs.spawn_from_mask(mask)
    frame = np.full((120, 120, 3), 200, np.uint8)
    out = fs.render(frame)
    changed = np.argwhere(out.mean(axis=2) < 150)
    height = changed[:, 0].max() - changed[:, 0].min() + 1
    width = changed[:, 1].max() - changed[:, 1].min() + 1
    assert height / max(width, 1) > 2.0


def test_render_charge_flick_does_not_mutate_input():
    frame = np.full((16, 16, 3), 90, np.uint8)
    original = frame.copy()
    out = render_charge_flick(frame, 0.8)
    assert np.array_equal(frame, original)
    assert out is not frame


def test_render_charge_flick_zero_progress_keeps_frame():
    frame = np.full((16, 16, 3), 90, np.uint8)
    out = render_charge_flick(frame, 0)
    assert np.array_equal(out, frame)


def test_render_charge_flick_is_deterministic():
    frame = np.full((16, 16, 3), 90, np.uint8)
    first = render_charge_flick(frame, 0.5)
    second = render_charge_flick(frame, 0.5)
    assert np.array_equal(first, second)


class _StubEffect:
    def __init__(self):
        self.active = False

    def update(self, now_ms):
        self.active = True

    def render(self, frame_bgr):
        return frame_bgr


class _StubJutsu:
    def __init__(self, name, gesture):
        self.name = name
        self.gesture = gesture
        self.effect = _StubEffect()


def test_registry_register_get_all_and_missing():
    registry = JutsuRegistry()
    assert registry.get("karasu_bunshin") is None
    assert registry.all() == []
    first = _StubJutsu("karasu_bunshin", "seal")
    second = _StubJutsu("kage_bunshin", "clone")
    registry.register(first)
    registry.register(second)
    assert registry.get("karasu_bunshin") is first
    assert registry.get("kage_bunshin") is second
    assert registry.all() == [first, second]


def test_stub_jutsu_matches_effect_and_jutsu_protocols():
    jutsu = _StubJutsu("karasu_bunshin", "seal")
    assert isinstance(jutsu, Jutsu)
    assert isinstance(jutsu.effect, Effect)
    jutsu.effect.update(0)
    assert jutsu.effect.active is True
    frame = np.zeros((4, 4, 3), np.uint8)
    assert jutsu.effect.render(frame) is frame
