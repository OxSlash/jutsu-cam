from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

LIFETIME_S = 1.2
FADE_START_S = 0.7
MAX_DT_S = 0.12
MIN_DT_S = 1e-6
DRAG_COEFF = 1.4
LIFT_PX_S2 = 60.0
GRAVITY_PX_S2 = 90.0
FLAP_RATE = 11.0
SPEED_MIN_PX_S = 120.0
SPEED_MAX_PX_S = 260.0
UP_BIAS = 0.55
MARGIN_PX = 24.0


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
    heading: float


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

    def spawn_from_mask(self, mask: np.ndarray, count: int | None = None) -> None:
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

    def update(self, dt_ms: int) -> None:
        dt = min(max(float(dt_ms) / 1000.0, MIN_DT_S), MAX_DT_S)
        survivors: list[Crow] = []
        for crow in self.particles:
            crow.age_s += dt
            drag = math.exp(-DRAG_COEFF * dt)
            crow.vx *= drag
            crow.vy = crow.vy * drag + (GRAVITY_PX_S2 - LIFT_PX_S2) * dt
            crow.x += crow.vx * dt
            crow.y += crow.vy * dt
            crow.heading = math.atan2(crow.vy, crow.vx)
            crow.flap_phase += FLAP_RATE * dt
            if crow.age_s <= FADE_START_S:
                crow.alpha = 1.0
            else:
                span = LIFETIME_S - FADE_START_S
                crow.alpha = max(0.0, 1.0 - (crow.age_s - FADE_START_S) / span)
            if crow.alpha <= 0.0:
                continue
            if (
                -MARGIN_PX <= crow.x < self.width + MARGIN_PX
                and -MARGIN_PX <= crow.y < self.height + MARGIN_PX
            ):
                survivors.append(crow)
        self.particles = survivors

    def render(self, frame_bgr: np.ndarray) -> np.ndarray:
        if self.particle_count == 0 or frame_bgr.ndim != 3:
            return frame_bgr
        height, width = frame_bgr.shape[0], frame_bgr.shape[1]
        buffer = frame_bgr.astype(np.float32, copy=True)
        for crow in self.particles:
            alpha = float(np.clip(crow.alpha, 0.0, 1.0))
            if alpha <= 0.0:
                continue
            self._draw_crow(buffer, crow, alpha, width, height)
        return np.clip(buffer, 0.0, 255.0).astype(np.uint8)

    def _draw_crow(
        self, buffer: np.ndarray, crow: Crow, alpha: float, width: int, height: int
    ) -> None:
        size = float(crow.size)
        reach = int(math.ceil(size * 1.05)) + 2
        cx = int(round(crow.x))
        cy = int(round(crow.y))
        x0 = cx - reach
        x1 = cx + reach + 1
        y0 = cy - reach
        y1 = cy + reach + 1
        if x1 <= 0 or y1 <= 0 or x0 >= width or y0 >= height:
            return
        patch_w = x1 - x0
        patch_h = y1 - y0
        mask = np.zeros((patch_h, patch_w), np.uint8)
        ox = float(cx - x0)
        oy = float(cy - y0)
        cos_h = math.cos(crow.heading)
        sin_h = math.sin(crow.heading)

        def to_patch(lx: float, ly: float) -> tuple[int, int]:
            px = ox + lx * cos_h - ly * sin_h
            py = oy + lx * sin_h + ly * cos_h
            return (int(round(px)), int(round(py)))

        body_axes = (max(int(round(size * 0.32)), 1), max(int(round(size * 0.13)), 1))
        cv2.ellipse(
            mask,
            to_patch(0.0, 0.0),
            body_axes,
            math.degrees(crow.heading),
            0.0,
            360.0,
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        head_center = to_patch(size * 0.36, 0.0)
        cv2.circle(
            mask,
            head_center,
            max(int(round(size * 0.13)), 1),
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        beak = np.array(
            [
                to_patch(size * 0.46, size * 0.05),
                to_patch(size * 0.70, 0.0),
                to_patch(size * 0.46, -size * 0.05),
            ],
            np.int32,
        )
        cv2.fillPoly(mask, [beak], 255, lineType=cv2.LINE_AA)
        tail = np.array(
            [
                to_patch(-size * 0.24, size * 0.10),
                to_patch(-size * 0.60, size * 0.20),
                to_patch(-size * 0.52, 0.0),
                to_patch(-size * 0.60, -size * 0.20),
                to_patch(-size * 0.24, -size * 0.10),
            ],
            np.int32,
        )
        cv2.fillPoly(mask, [tail], 255, lineType=cv2.LINE_AA)
        spread = 0.35 + 0.65 * abs(math.sin(crow.flap_phase))
        wing_span = size * 0.68 * spread
        sweep = size * 0.14 * math.cos(crow.flap_phase)
        for side in (1.0, -1.0):
            wing = np.array(
                [
                    to_patch(size * 0.18, side * size * 0.06),
                    to_patch(size * 0.14 + sweep, side * wing_span * 0.42),
                    to_patch(size * 0.00 + sweep, side * wing_span * 0.78),
                    to_patch(-size * 0.18, side * wing_span),
                    to_patch(-size * 0.22, side * wing_span * 0.72),
                    to_patch(-size * 0.26, side * wing_span * 0.38),
                    to_patch(-size * 0.18, side * size * 0.06),
                ],
                np.int32,
            )
            cv2.fillPoly(mask, [wing], 255, lineType=cv2.LINE_AA)
        px0 = max(x0, 0)
        py0 = max(y0, 0)
        px1 = min(x1, width)
        py1 = min(y1, height)
        if px1 <= px0 or py1 <= py0:
            return
        sub = mask[py0 - y0 : py1 - y0, px0 - x0 : px1 - x0]
        blend = (sub.astype(np.float32) / 255.0) * alpha
        patch = buffer[py0:py1, px0:px1]
        patch *= (1.0 - blend)[..., None]

    def _spawn(self, x: float, y: float, center_x: float, center_y: float) -> None:
        angle = math.atan2(y - center_y, x - center_x)
        angle += float(self.rng.uniform(-0.7, 0.7))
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
                heading=angle,
            )
        )
