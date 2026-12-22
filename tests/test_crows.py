import math

import numpy as np

from jutsucam.effects.crows import CrowSystem


def _single_crow(size=120, width=300, height=300, flap=math.pi / 2, vx=120.0):
    cs = CrowSystem(
        count=1, size_min=size, size_max=size, width=width, height=height, seed=5
    )
    mask = np.zeros((height, width), np.uint8)
    mask[height // 2 : height // 2 + 1, width // 2 : width // 2 + 1] = 255
    cs.spawn_from_mask(mask)
    crow = cs.particles[0]
    crow.vx = vx
    crow.vy = 0.0
    crow.heading = 0.0
    crow.flap_phase = flap
    cs.update(1)
    frame = np.full((height, width, 3), 200, np.uint8)
    return cs.render(frame), crow, size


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


def test_crow_has_no_red_eye():
    out, _, _ = _single_crow()
    red = (out[..., 2].astype(np.int16) - out[..., 0].astype(np.int16)) > 60
    assert int(red.sum()) == 0


def test_crow_wings_sweep_backward():
    out, crow, size = _single_crow(size=120, flap=math.pi / 2)
    dark = out.mean(axis=2) < 100
    ys, xs = np.nonzero(dark)
    wing_band = np.abs(ys - crow.y) > size * 0.35
    assert int(wing_band.sum()) > 0
    assert float(xs[wing_band].mean()) < crow.x


def test_crow_is_motion_stretched_along_velocity():
    def extent(out):
        dark = out.mean(axis=2) < 100
        ys, xs = np.nonzero(dark)
        return int(xs.max() - xs.min() + 1)

    slow, _, _ = _single_crow(vx=20.0)
    fast, _, _ = _single_crow(vx=600.0)
    assert extent(fast) > extent(slow)


def test_crow_wings_have_feather_fingers():
    out, _, _ = _single_crow()
    dark = out.mean(axis=2) < 100
    best = 0
    for col in range(20, 280):
        line = dark[:, col]
        transitions = int(np.sum(line[1:] != line[:-1]))
        best = max(best, transitions)
    assert best >= 6


def test_crow_has_a_thin_beak():
    out, crow, size = _single_crow(size=120, flap=math.pi / 2)
    dark = out.mean(axis=2) < 100
    ys, xs = np.nonzero(dark)
    nose = float(xs.max()) - crow.x
    assert nose > size * 0.45
    beak_band = dark[int(crow.y) - 2 : int(crow.y) + 3, int(crow.x + size * 0.45) :]
    assert int(beak_band.sum()) < size * 6


def test_crow_wings_are_curved_not_flat():
    out, crow, size = _single_crow(size=140, flap=math.pi / 2)
    dark = out.mean(axis=2) < 100
    wing = dark[: int(crow.y - size * 0.2), :]
    ys, xs = np.nonzero(wing)
    assert ys.size > 0
    span_top = int(ys.min())
    top_band = xs[ys < span_top + 8]
    root_band = xs[ys > int(crow.y - size * 0.45)]
    assert root_band.size > 0
    assert float(top_band.mean()) < float(root_band.mean())


def test_crow_wingspan_dominates_body_length():
    out, crow, size = _single_crow(size=120, flap=math.pi / 2)
    dark = out.mean(axis=2) < 100
    ys, xs = np.nonzero(dark)
    span = float(ys.max() - ys.min() + 1)
    length = float(xs.max() - xs.min() + 1)
    assert span > length


def test_crow_wings_sweep_backward_along_body():
    out, crow, size = _single_crow(size=140, flap=math.pi / 2)
    dark = out.mean(axis=2) < 100
    ys, xs = np.nonzero(dark)
    wing = ys < crow.y - size * 0.2
    assert int(wing.sum()) > 0
    wing_chord = float(xs[wing].max() - xs[wing].min() + 1)
    wing_span = float(ys[wing].max() - ys[wing].min() + 1)
    assert wing_chord > wing_span


def test_crow_wings_are_semi_transparent():
    out, crow, size = _single_crow(size=140, flap=math.pi / 2)
    gray = out.mean(axis=2)
    wing_band = gray[int(crow.y - size * 0.8) : int(crow.y - size * 0.35), :]
    mid = (wing_band > 90) & (wing_band < 185)
    assert int(mid.sum()) > 200


def test_crow_wing_edges_are_softer_than_body():
    out, crow, size = _single_crow(size=140, flap=math.pi / 2)
    gray = out.mean(axis=2).astype(np.float32)
    grad = np.abs(np.diff(gray, axis=1))
    head_edge = grad[
        int(crow.y) - 6 : int(crow.y) + 6,
        int(crow.x + size * 0.3) : int(crow.x + size * 0.6),
    ]
    wing_band = grad[int(crow.y - size * 0.85) : int(crow.y - size * 0.4), :]
    assert float(head_edge.max()) > float(wing_band.max())


def test_crows_fly_outward_not_only_upward():
    cs = CrowSystem(count=40, size_min=20, size_max=40, width=800, height=800, seed=11)
    mask = np.zeros((800, 800), np.uint8)
    mask[380:420, 380:420] = 255
    cs.spawn_from_mask(mask)
    upward = sum(1 for c in cs.particles if c.vy < -40.0)
    sideways = sum(1 for c in cs.particles if abs(c.vx) > 40.0)
    assert sideways >= upward


def test_crows_have_individual_flap_rates():
    cs = CrowSystem(count=12, size_min=20, size_max=40, width=400, height=400, seed=3)
    mask = np.zeros((400, 400), np.uint8)
    mask[190:210, 190:210] = 255
    cs.spawn_from_mask(mask)
    rates = {round(c.flap_rate, 3) for c in cs.particles}
    assert len(rates) > 1


def test_crows_reach_fast_initial_speed():
    cs = CrowSystem(count=30, size_min=20, size_max=40, width=800, height=800, seed=5)
    mask = np.zeros((800, 800), np.uint8)
    mask[380:420, 380:420] = 255
    cs.spawn_from_mask(mask)
    fastest = max(math.hypot(c.vx, c.vy) for c in cs.particles)
    assert fastest > 300.0


def test_crows_spawn_to_mask_converge_inward():
    cs = CrowSystem(count=20, size_min=20, size_max=40, width=400, height=400, seed=2)
    mask = np.zeros((400, 400), np.uint8)
    mask[180:220, 180:220] = 255
    cs.spawn_to_mask(mask)
    assert cs.particle_count == 20
    before = [math.hypot(c.x - 200.0, c.y - 200.0) for c in cs.particles]
    for _ in range(20):
        cs.update(16)
    after = [math.hypot(c.x - 200.0, c.y - 200.0) for c in cs.particles]
    assert after
    assert sum(after) / len(after) < sum(before) / len(before)


def test_crows_spawn_to_mask_empty_mask_does_nothing():
    cs = CrowSystem(count=20, size_min=20, size_max=40, width=400, height=400, seed=2)
    cs.spawn_to_mask(np.zeros((400, 400), np.uint8))
    assert cs.particle_count == 0


def test_crow_render_draws_small_before_large(monkeypatch):
    cs = CrowSystem(count=3, size_min=20, size_max=60, width=200, height=200, seed=1)
    mask = np.zeros((200, 200), np.uint8)
    mask[90:110, 90:110] = 255
    cs.spawn_from_mask(mask)
    for crow, size in zip(cs.particles, (55.0, 22.0, 38.0)):
        crow.size = size
    order = []
    monkeypatch.setattr(
        cs,
        "_draw_crow",
        lambda buf, crow, alpha, w, h: order.append(crow.size),
    )
    frame = np.full((200, 200, 3), 200, np.uint8)
    cs.render(frame)
    assert order == sorted(order)


def test_crow_edges_are_softened():
    out, _, _ = _single_crow()
    gray = out.mean(axis=2)
    soft = (gray > 110) & (gray < 190)
    assert int(soft.sum()) > 1500