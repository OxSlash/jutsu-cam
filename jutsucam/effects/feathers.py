from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

from jutsucam.effects.sprites import blit, mip_chain

GRAVITY_PX_S2 = 140.0
DRAG_COEFF = 2.6
SWAY_AMPLITUDE_PX = 9.0
SWAY_RATE = 3.0
SWAY_FADE_START_S = 0.6
SWAY_FADE_END_S = 1.8
ALPHA_LIFETIME_S = 2.2
ALPHA_FADE_START_S = 1.0
MAX_DT_S = 0.12
MIN_DT_S = 1e-6
MAX_RENDER_SIZE_PX = 64.0
TINT_BGR = (105.0, 82.0, 70.0)


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    alpha: float
    sway_phase: float


@dataclass
class _Motion:
    world_x: float
    age_s: float = 0.0


class FeatherSystem:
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
        self.particles: list[Particle] = []
        self._motion: list[_Motion] = []

    @property
    def particle_count(self) -> int:
        return len(self.particles)

    def spawn_from_mask(self, mask: np.ndarray, count: int | None = None) -> None:
        if count is None:
            count = self.count
        count = max(int(count), 0)
        mask = np.asarray(mask)
        if mask.ndim == 3:
            mask = mask[:, :, 0]
        rows, cols = np.nonzero(mask >= 255)
        if rows.size == 0:
            return
        chosen = self.rng.integers(0, rows.size, size=count)
        for row, col in zip(rows[chosen], cols[chosen]):
            self._spawn(float(col), float(row))

    def spawn_to_mask(self, mask: np.ndarray, count: int | None = None) -> None:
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
        top = float(rows.min())
        spread = float(max(cols.max() - cols.min(), rows.max() - rows.min()))
        for _ in range(count):
            x = center_x + float(self.rng.uniform(-spread * 0.8, spread * 0.8))
            y = top + spread * float(self.rng.uniform(0.9, 1.8))
            self.particles.append(
                Particle(
                    x=x,
                    y=y,
                    vx=float(self.rng.uniform(-18.0, 18.0)),
                    vy=-float(self.rng.uniform(90.0, 170.0)),
                    size=float(self.rng.uniform(self.size_min, self.size_max)),
                    alpha=1.0,
                    sway_phase=float(self.rng.uniform(0.0, 2.0 * math.pi)),
                )
            )
            self._motion.append(_Motion(world_x=x))

    def update(self, dt_ms: int) -> None:
        dt = min(max(float(dt_ms) / 1000.0, MIN_DT_S), MAX_DT_S)
        survivors: list[Particle] = []
        surviving_motion: list[_Motion] = []
        for particle, motion in zip(self.particles, self._motion):
            motion.age_s += dt
            drag = math.exp(-DRAG_COEFF * dt)
            particle.vx = particle.vx * drag
            particle.vy = particle.vy * drag + GRAVITY_PX_S2 * dt
            motion.world_x += particle.vx * dt
            sway_scale = _decay_scale(motion.age_s, SWAY_FADE_START_S, SWAY_FADE_END_S)
            sway = (
                SWAY_AMPLITUDE_PX
                * sway_scale
                * math.sin(SWAY_RATE * motion.age_s + particle.sway_phase)
            )
            particle.x = motion.world_x + sway
            particle.y += particle.vy * dt
            particle.alpha = 1.0 - _decay_scale(
                motion.age_s, ALPHA_FADE_START_S, ALPHA_LIFETIME_S
            )
            if particle.alpha <= 0.0:
                continue
            margin = self.size_max
            if (
                -margin <= particle.x < self.width + margin
                and -margin <= particle.y < self.height + margin
            ):
                survivors.append(particle)
                surviving_motion.append(motion)
        self.particles = survivors
        self._motion = surviving_motion

    def render(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.particle_count == 0 or frame_bgr.ndim != 3:
            return frame_bgr
        buffer = frame_bgr.copy()
        mips = _feather_mips()
        for particle, motion in zip(self.particles, self._motion):
            size = min(float(particle.size), MAX_RENDER_SIZE_PX)
            alpha = float(np.clip(particle.alpha, 0.0, 1.0))
            if alpha <= 0.0:
                continue
            level = 0
            while level < len(mips) - 1 and mips[level + 1].shape[0] >= size * 1.6:
                level += 1
            sprite = mips[level]
            unit = size * 1.6 / sprite.shape[0]
            phase = particle.sway_phase
            angle = 0.35 * math.sin(phase) + 0.8 * math.sin(
                2.2 * motion.age_s
            ) * math.cos(phase)
            flip = 0.45 + 0.55 * abs(math.cos(3.0 * motion.age_s + phase * 0.0))
            cos_a, sin_a = math.cos(angle), math.sin(angle)
            matrix = np.array(
                [
                    [cos_a * unit * flip, -sin_a * unit, 0.0],
                    [sin_a * unit * flip, cos_a * unit, 0.0],
                ]
            )
            anchor = matrix[:, :2] @ np.array(
                [sprite.shape[1] / 2.0, sprite.shape[0] / 2.0]
            )
            matrix[0, 2] = particle.x - anchor[0]
            matrix[1, 2] = particle.y - anchor[1]
            blit(buffer, sprite, matrix, alpha, TINT_BGR)
        return buffer

    def _spawn(self, x: float, y: float) -> None:
        size = float(self.rng.uniform(self.size_min, self.size_max))
        vx = float(self.rng.uniform(-25.0, 25.0))
        vy = float(self.rng.uniform(-80.0, -35.0))
        sway_phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.particles.append(
            Particle(
                x=x,
                y=y,
                vx=vx,
                vy=vy,
                size=size,
                alpha=1.0,
                sway_phase=sway_phase,
            )
        )
        self._motion.append(_Motion(world_x=x))


@lru_cache(maxsize=1)
def _feather_mips() -> list[np.ndarray]:
    height, width = 256, 96
    shade = np.zeros((height, width), np.uint8)
    alpha = np.zeros((height, width), np.uint8)
    outline = np.array(
        [
            (48, 6),
            (62, 40),
            (70, 92),
            (66, 130),
            (71, 138),
            (65, 144),
            (62, 182),
            (52, 212),
            (44, 212),
            (32, 178),
            (27, 128),
            (33, 122),
            (27, 114),
            (30, 62),
            (40, 24),
        ],
        np.int32,
    )
    cv2.fillPoly(shade, [outline], 16, cv2.LINE_AA)
    cv2.fillPoly(alpha, [outline], 245, cv2.LINE_AA)
    for y in range(40, 200, 14):
        for edge in (26, 72):
            cv2.line(shade, (48, y), (edge, y - 26), 40, 2, cv2.LINE_AA)
    shade[alpha == 0] = 0
    cv2.line(shade, (48, 18), (48, 212), 150, 3, cv2.LINE_AA)
    cv2.line(alpha, (48, 210), (48, 250), 230, 4, cv2.LINE_AA)
    cv2.line(shade, (48, 212), (48, 250), 90, 4, cv2.LINE_AA)
    sprite = cv2.merge([shade, alpha, np.zeros_like(alpha)])
    return mip_chain(cv2.GaussianBlur(sprite, (3, 3), 0), 4)


def _decay_scale(age_s: float, start_s: float, end_s: float) -> float:
    span = end_s - start_s
    if span <= 0.0:
        return 1.0 if age_s >= end_s else 0.0
    fraction = (age_s - start_s) / span
    if fraction <= 0.0:
        return 0.0
    if fraction >= 1.0:
        return 1.0
    return fraction