import numpy as np

from jutsucam.effects.crows import CrowSystem


def test_crow_spawn_from_mask_creates_particles():
    cs = CrowSystem(count=15, size_min=20, size_max=40, width=200, height=200, seed=1)
    mask = np.zeros((200, 200), np.uint8)
    mask[80:120, 80:120] = 255
    cs.spawn_from_mask(mask)
    assert cs.particle_count == 15


def test_crow_spawn_empty_mask_does_nothing():
    cs = CrowSystem(count=15, size_min=20, size_max=40, width=200, height=200, seed=1)
    cs.spawn_from_mask(np.zeros((200, 200), np.uint8))
    assert cs.particle_count == 0


def test_crows_move_and_expire():
    cs = CrowSystem(count=10, size_min=20, size_max=40, width=400, height=400, seed=1)
    mask = np.zeros((400, 400), np.uint8)
    mask[190:210, 190:210] = 255
    cs.spawn_from_mask(mask)
    start = [(p.x, p.y) for p in cs.particles]
    for _ in range(30):
        cs.update(16)
    moved = [(p.x, p.y) for p in cs.particles]
    assert moved != start
    for _ in range(200):
        cs.update(16)
    assert cs.particle_count == 0


def test_crow_render_changes_pixels_without_mutating():
    cs = CrowSystem(count=10, size_min=20, size_max=40, width=200, height=200, seed=1)
    mask = np.zeros((200, 200), np.uint8)
    mask[90:110, 90:110] = 255
    cs.spawn_from_mask(mask)
    cs.update(16)
    frame = np.full((200, 200, 3), 200, np.uint8)
    before = frame.copy()
    out = cs.render(frame)
    assert np.array_equal(frame, before)
    assert not np.array_equal(out, frame)
    assert out.mean() < frame.mean()


def test_crow_render_without_particles_is_noop():
    cs = CrowSystem(count=10, size_min=20, size_max=40, width=200, height=200, seed=1)
    frame = np.full((200, 200, 3), 200, np.uint8)
    assert np.array_equal(cs.render(frame), frame)
