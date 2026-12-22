from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from jutsucam.effects.crow_sprite import (
    FRAMES,
    MIP_LEVELS,
    RES,
    X_MIN,
    Y_MAX,
    crow_frames,
)
from jutsucam.effects.sprites import blit

LIFETIME_S = 3.0
FADE_START_S = 1.7
MAX_DT_S = 0.12
MIN_DT_S = 1e-6
DRAG_COEFF = 0.85
LIFT_PX_S2 = 60.0
GRAVITY_PX_S2 = 45.0
SPEED_MIN_PX_S = 160.0
SPEED_MAX_PX_S = 480.0
UP_BIAS = 0.20
MARGIN_PX = 96.0
FLAP_RATE_MIN = 11.0
FLAP_RATE_MAX = 18.0
SPREAD_MAX_RAD = 0.85
STRETCH_MAX = 0.35
STRETCH_SPEED_REF = 600.0
GATHER_DURATION_S = 1.2
GATHER_STAGGER = 0.3
FADE_IN_S = 0.12
TRAIL_S = 0.028
TRAIL_ALPHA = 0.28
TRAIL_SPEED_MIN = 140.0
TINT_BGR = (105.0, 82.0, 70.0)


@dataclass
class Crow:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    alpha: float
    age_s: float
    flap_phase: float
    flap_rate: float
    heading: float
    delay_s: float = 0.0
    start_x: float = 0.0
    start_y: float = 0.0
    target_x: float = 0.0
    target_y: float = 0.0
    duration_s: float = 0.0


class CrowSystem:
    def __init__(
        self,
        count: int,
        size_min: int,
        size_max: int,
        width: int,
        height: int,
        seed: int | None = None,
    ) -> None:
        self.count = max(int(count), 0)
        self.size_min = max(int(size_min), 1)
        self.size_max = max(int(size_max), self.size_min)
        self.width = int(width)
        self.height = int(height)
        self.rng = np.random.default_rng(seed)
        self.particles: list[Crow] = []

    @property
    def particle_count(self) -> int:
        return len(self.particles)

    def spawn_from_mask(
        self, mask: np.ndarray, count: int | None = None, stagger_s: float = 0.0
    ) -> None:
        if count is None:
            count = self.count
        count = max(int(count), 0)
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[:, :, 0]
        rows, cols = np.nonzero(m >= 255)
        if rows.size == 0:
            return
        center_x = float(cols.mean())
        center_y = float(rows.mean())
        chosen = self.rng.integers(0, rows.size, size=count)
        for index in chosen:
            x = float(cols[index])
            y = float(rows[index])
            self._spawn(x, y, center_x, center_y)
            if stagger_s > 0.0:
                self.particles[-1].delay_s = float(self.rng.uniform(0.0, stagger_s))
                self.particles[-1].alpha = 0.0

    def update(self, dt_ms: int) -> None:
        dt = min(max(float(dt_ms) / 1000.0, MIN_DT_S), MAX_DT_S)
        survivors: list[Crow] = []
        for crow in self.particles:
            if crow.delay_s > 0.0:
                crow.delay_s -= dt
                survivors.append(crow)
                continue
            crow.age_s += dt
            crow.flap_phase += crow.flap_rate * dt
            if crow.duration_s > 0.0:
                if self._gather(crow, dt):
                    survivors.append(crow)
                continue
            drag = math.exp(-DRAG_COEFF * dt)
            crow.vx *= drag
            crow.vy = crow.vy * drag + (GRAVITY_PX_S2 - LIFT_PX_S2) * dt
            crow.x += crow.vx * dt
            crow.y += crow.vy * dt
            crow.heading = math.atan2(crow.vy, crow.vx)
            fade_out = (crow.age_s - FADE_START_S) / (LIFETIME_S - FADE_START_S)
            crow.alpha = 1.0 - min(max(fade_out, 0.0), 1.0)
            if crow.alpha <= 0.0:
                continue
            if (
                -MARGIN_PX <= crow.x < self.width + MARGIN_PX
                and -MARGIN_PX <= crow.y < self.height + MARGIN_PX
            ):
                survivors.append(crow)
        self.particles = survivors

    def _gather(self, crow: Crow, dt: float) -> bool:
        progress = min(crow.age_s / crow.duration_s, 1.0)
        if progress >= 1.0:
            return False
        eased = progress * progress * (3.0 - 2.0 * progress)
        eased = 0.35 * progress + 0.65 * eased
        x = crow.start_x + (crow.target_x - crow.start_x) * eased
        y = crow.start_y + (crow.target_y - crow.start_y) * eased
        crow.vx = (x - crow.x) / dt
        crow.vy = (y - crow.y) / dt
        crow.x = x
        crow.y = y
        crow.heading = math.atan2(crow.vy, crow.vx)
        fade_in = min(crow.age_s / (FADE_IN_S * 2.0), 1.0)
        fade_out = max((progress - 0.7) / 0.3, 0.0)
        crow.alpha = fade_in * (1.0 - min(fade_out, 1.0))
        return True

    def render(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.particle_count == 0 or frame_bgr.ndim != 3:
            return frame_bgr
        height, width = frame_bgr.shape[0], frame_bgr.shape[1]
        buffer = frame_bgr.copy()
        for crow in sorted(self.particles, key=lambda item: item.size):
            alpha = float(np.clip(crow.alpha, 0.0, 1.0))
            if alpha <= 0.0:
                continue
            self._draw_crow(buffer, crow, alpha, width, height)
        return buffer

    def _draw_crow(
        self, buffer: np.ndarray, crow: Crow, alpha: float, width: int, height: int
    ) -> None:
        size = float(crow.size)
        speed = math.hypot(crow.vx, crow.vy)
        stretch = 1.0 + STRETCH_MAX * min(speed / STRETCH_SPEED_REF, 1.0)
        level = 0
        while level < MIP_LEVELS - 1 and RES / 2 ** (level + 1) >= size:
            level += 1
        index = int(round(crow.flap_phase / (2.0 * math.pi) * FRAMES)) % FRAMES
        sprite = crow_frames()[index][level]
        res = RES / 2**level
        cos_h = math.cos(crow.heading)
        sin_h = math.sin(crow.heading)
        unit = size / res
        ox = -X_MIN * res
        oy = Y_MAX * res
        matrix = np.array(
            [
                [cos_h * stretch * unit, -sin_h * unit, 0.0],
                [sin_h * stretch * unit, cos_h * unit, 0.0],
            ]
        )
        anchor = matrix[:, :2] @ np.array([ox, oy])
        matrix[0, 2] = crow.x - anchor[0]
        matrix[1, 2] = crow.y - anchor[1]
        if speed > TRAIL_SPEED_MIN:
            trail = matrix.copy()
            trail[0, 2] -= crow.vx * TRAIL_S
            trail[1, 2] -= crow.vy * TRAIL_S
            blit(buffer, sprite, trail, alpha * TRAIL_ALPHA, TINT_BGR)
        blit(buffer, sprite, matrix, alpha, TINT_BGR)

    def spawn_to_mask(
        self,
        mask: np.ndarray,
        count: int | None = None,
        duration_s: float = GATHER_DURATION_S,
    ) -> None:
        if count is None:
            count = self.count
        count = max(int(count), 0)
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[:, :, 0]
        rows, cols = np.nonzero(m >= 255)
        if rows.size == 0:
            return
        center_x = float(cols.mean())
        center_y = float(rows.mean())
        ring = max(
            float(max(cols.max() - cols.min(), rows.max() - rows.min())) * 0.75, 24.0
        )
        chosen = self.rng.integers(0, rows.size, size=count)
        for order, index in enumerate(chosen):
            angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
            distance = ring * float(self.rng.uniform(0.9, 1.4))
            x = center_x + math.cos(angle) * distance
            y = center_y + math.sin(angle) * distance
            target_x = center_x + (float(cols[index]) - center_x) * 0.6
            target_y = center_y + (float(rows[index]) - center_y) * 0.6
            delay = duration_s * GATHER_STAGGER * order / max(count, 1)
            self._spawn_toward(x, y, target_x, target_y)
            crow = self.particles[-1]
            crow.alpha = 0.0
            crow.delay_s = delay
            crow.duration_s = max(duration_s - delay, MIN_DT_S)
            crow.start_x, crow.start_y = x, y
            crow.target_x, crow.target_y = target_x, target_y

    def _spawn_toward(
        self, x: float, y: float, center_x: float, center_y: float
    ) -> None:
        angle = math.atan2(center_y - y, center_x - x)
        angle += float(self.rng.uniform(-0.25, 0.25))
        distance = math.hypot(center_x - x, center_y - y)
        speed = max(min(distance * 3.0, SPEED_MAX_PX_S), 60.0)
        self.particles.append(
            Crow(
                x=x,
                y=y,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed,
                size=float(self.rng.uniform(self.size_min, self.size_max)),
                alpha=1.0,
                age_s=0.0,
                flap_phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                flap_rate=float(self.rng.uniform(FLAP_RATE_MIN, FLAP_RATE_MAX)),
                heading=angle,
            )
        )

    def _spawn(self, x: float, y: float, center_x: float, center_y: float) -> None:
        angle = math.atan2(y - center_y, x - center_x)
        angle += float(self.rng.uniform(-SPREAD_MAX_RAD, SPREAD_MAX_RAD))
        angle = UP_BIAS * -math.pi / 2.0 + (1.0 - UP_BIAS) * angle
        speed = float(self.rng.uniform(SPEED_MIN_PX_S, SPEED_MAX_PX_S))
        self.particles.append(
            Crow(
                x=x,
                y=y,
                vx=math.cos(angle) * speed,
                vy=math.sin(angle) * speed,
                size=float(self.rng.uniform(self.size_min, self.size_max)),
                alpha=1.0,
                age_s=0.0,
                flap_phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                flap_rate=float(self.rng.uniform(FLAP_RATE_MIN, FLAP_RATE_MAX)),
                heading=angle,
            )
        )