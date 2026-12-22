from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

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
            sway = SWAY_AMPLITUDE_PX * sway_scale * math.sin(
                SWAY_RATE * motion.age_s + particle.sway_phase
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
        height, width = frame_bgr.shape[0], frame_bgr.shape[1]
        buffer = frame_bgr.astype(np.float32, copy=True)
        for particle in self.particles:
            size = min(float(particle.size), MAX_RENDER_SIZE_PX)
            alpha = float(np.clip(particle.alpha, 0.0, 1.0))
            if alpha <= 0.0:
                continue
            center_x = int(math.floor(particle.x))
            center_y = int(math.floor(particle.y))
            radius_x = max(int(round(size * 0.28)), 1)
            radius_y = max(int(round(size * 0.75)), 1)
            angle = math.degrees(0.35 * math.sin(particle.sway_phase))
            x0 = center_x - radius_y - 1
            x1 = center_x + radius_y + 2
            y0 = center_y - radius_y - 1
            y1 = center_y + radius_y + 2
            if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
                continue
            patch = buffer[max(y0, 0) : min(y1, height), max(x0, 0) : min(x1, width)]
            if patch.size == 0:
                continue
            full_h = y1 - y0
            full_w = x1 - x0
            overlay = np.zeros((full_h, full_w, 4), np.float32)
            center = (full_w // 2, full_h // 2)
            cv2.ellipse(
                overlay,
                center,
                (radius_x, radius_y),
                angle,
                0.0,
                360.0,
                (0.0, 0.0, 0.0, 1.0),
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
            cv2.line(
                overlay,
                (center[0], center[1] - radius_y),
                (center[0], center[1] + radius_y),
                (0.0, 0.0, 0.0, 0.55),
                max(int(round(radius_x * 0.35)), 1),
                lineType=cv2.LINE_AA,
            )
            patch_h, patch_w = patch.shape[0], patch.shape[1]
            crop = overlay[
                max(-y0, 0) : max(-y0, 0) + patch_h,
                max(-x0, 0) : max(-x0, 0) + patch_w,
            ]
            blend_alpha = alpha * crop[..., 3:4]
            patch[..., 0:3] *= 1.0 - blend_alpha
        return np.clip(buffer, 0.0, 255.0).astype(np.uint8)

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
