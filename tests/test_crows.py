import math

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


def test_crow_has_red_eye():
    cs = CrowSystem(count=1, size_min=120, size_max=120, width=300, height=300, seed=5)
    mask = np.zeros((300, 300), np.uint8)
    mask[150:151, 150:151] = 255
    cs.spawn_from_mask(mask)
    cs.particles[0].vx = 120.0
    cs.particles[0].vy = 0.0
    cs.particles[0].heading = 0.0
    cs.particles[0].flap_phase = math.pi / 2
    cs.update(1)
    frame = np.full((300, 300, 3), 200, np.uint8)
    out = cs.render(frame)
    red_pixels = (out[..., 2] > 120) & (out[..., 1] < 90) & (out[..., 0] < 90)
    assert int(red_pixels.sum()) >= 4


def test_crow_wings_have_feather_fingers():
    cs = CrowSystem(count=1, size_min=120, size_max=120, width=300, height=300, seed=5)
    mask = np.zeros((300, 300), np.uint8)
    mask[150:151, 150:151] = 255
    cs.spawn_from_mask(mask)
    cs.particles[0].vx = 120.0
    cs.particles[0].vy = 0.0
    cs.particles[0].heading = 0.0
    cs.particles[0].flap_phase = math.pi / 2
    cs.update(1)
    frame = np.full((300, 300, 3), 200, np.uint8)
    out = cs.render(frame)
    dark = out.mean(axis=2) < 100
    best = 0
    for row in range(20, 280):
        line = dark[row, :]
        transitions = int(np.sum(line[1:] != line[:-1]))
        best = max(best, transitions)
    assert best >= 8