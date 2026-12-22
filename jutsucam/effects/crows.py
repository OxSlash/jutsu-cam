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
SPEED_MIN_PX_S = 160.0
SPEED_MAX_PX_S = 480.0
UP_BIAS = 0.20
MARGIN_PX = 24.0
WING_FINGERS = 11
TAIL_FEATHERS = 5
FLAP_RATE_MIN = 8.0
FLAP_RATE_MAX = 15.0
SPREAD_MIN_RAD = 0.25
SPREAD_MAX_RAD = 0.85
SOFT_EDGE_KERNEL = 5
WING_BLUR_KERNEL = 7
STRETCH_MAX = 0.9
STRETCH_SPEED_REF = 600.0
WING_SWEEP_START_DEG = 128.0
WING_SWEEP_END_DEG = 166.0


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
            crow.flap_phase += crow.flap_rate * dt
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
        for crow in sorted(self.particles, key=lambda item: item.size):
            alpha = float(np.clip(crow.alpha, 0.0, 1.0))
            if alpha <= 0.0:
                continue
            self._draw_crow(buffer, crow, alpha, width, height)
        return np.clip(buffer, 0.0, 255.0).astype(np.uint8)

    def _draw_crow(
        self, buffer: np.ndarray, crow: Crow, alpha: float, width: int, height: int
    ) -> None:
        size = float(crow.size)
        speed = math.hypot(crow.vx, crow.vy)
        stretch = 1.0 + STRETCH_MAX * min(speed / STRETCH_SPEED_REF, 1.0)
        reach = int(math.ceil(size * 1.15 * stretch)) + 2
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
        wing_mask = np.zeros((patch_h, patch_w), np.uint8)
        ox = float(cx - x0)
        oy = float(cy - y0)
        cos_h = math.cos(crow.heading)
        sin_h = math.sin(crow.heading)

        def to_patch(lx: float, ly: float) -> tuple[int, int]:
            sx = lx * stretch
            px = ox + sx * cos_h - ly * sin_h
            py = oy + sx * sin_h + ly * cos_h
            return (int(round(px)), int(round(py)))

        body_axes = (
            max(int(round(size * 0.30 * stretch)), 1),
            max(int(round(size * 0.12)), 1),
        )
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
        head_center = to_patch(size * 0.33, 0.0)
        cv2.circle(
            mask,
            head_center,
            max(int(round(size * 0.14)), 1),
            255,
            thickness=-1,
            lineType=cv2.LINE_AA,
        )
        beak = np.array(
            [
                to_patch(size * 0.40, size * 0.045),
                to_patch(size * 0.56, size * 0.015),
                to_patch(size * 0.64, 0.0),
                to_patch(size * 0.56, -size * 0.015),
                to_patch(size * 0.40, -size * 0.045),
            ],
            np.int32,
        )
        cv2.fillPoly(mask, [beak], 255, lineType=cv2.LINE_AA)
        tail_points = [to_patch(-size * 0.22, size * 0.10)]
        for i in range(TAIL_FEATHERS):
            frac = i / max(TAIL_FEATHERS - 1, 1)
            side = (frac - 0.5) * 2.0
            tip = to_patch(
                -size * 0.66 - size * 0.06 * (1.0 - abs(side)), side * size * 0.28
            )
            valley = to_patch(-size * 0.58, side * size * 0.16 + size * 0.06)
            tail_points.append(tip)
            tail_points.append(valley)
        tail_points.append(to_patch(-size * 0.22, -size * 0.10))
        cv2.fillPoly(mask, [np.array(tail_points, np.int32)], 255, lineType=cv2.LINE_AA)
        spread = 0.30 + 0.70 * abs(math.sin(crow.flap_phase))
        wing_span = size * 1.25 * spread
        sweep = size * 0.14 * math.cos(crow.flap_phase)
        for side in (1.0, -1.0):
            shoulder_x = size * 0.14
            shoulder_y = side * size * 0.06
            edge_points: list[tuple[float, float]] = []
            steps = WING_FINGERS * 2
            for i in range(steps):
                frac = i / max(steps - 1, 1)
                arc = math.sin(frac * math.pi * 0.5)
                edge_x = shoulder_x - size * 0.06 - frac * size * 0.52 * arc
                edge_y = shoulder_y + side * wing_span * (0.28 + 0.72 * arc)
                edge_points.append((edge_x, edge_y))
            points = [to_patch(shoulder_x, shoulder_y)]
            outer = []
            for i in range(WING_FINGERS):
                frac = i / max(WING_FINGERS - 1, 1)
                src = edge_points[min(int(frac * (steps - 1)), steps - 1)]
                feather_len = size * (0.42 - 0.20 * frac)
                tip_x = src[0] - feather_len * (0.85 - 0.25 * frac) + sweep * frac
                tip_y = src[1] + side * feather_len * 0.35
                valley = edge_points[min(int(frac * (steps - 1)), steps - 1)]
                outer.append(to_patch(valley[0], valley[1]))
                outer.append(to_patch(tip_x, tip_y))
            points.extend(outer)
            points.append(to_patch(-size * 0.18, side * size * 0.08))
            points.append(to_patch(-size * 0.10, side * size * 0.03))
            cv2.fillPoly(
                wing_mask, [np.array(points, np.int32)], 255, lineType=cv2.LINE_AA
            )
        px0 = max(x0, 0)
        py0 = max(y0, 0)
        px1 = min(x1, width)
        py1 = min(y1, height)
        if px1 <= px0 or py1 <= py0:
            return
        sub = mask[py0 - y0 : py1 - y0, px0 - x0 : px1 - x0]
        wing_sub = wing_mask[py0 - y0 : py1 - y0, px0 - x0 : px1 - x0]
        soft = cv2.GaussianBlur(sub, (SOFT_EDGE_KERNEL, SOFT_EDGE_KERNEL), sigmaX=0.0)
        wing_soft = cv2.GaussianBlur(
            wing_sub, (WING_BLUR_KERNEL, WING_BLUR_KERNEL), sigmaX=0.0
        )
        height_p, width_p = wing_sub.shape
        fade = np.ones((height_p, width_p), np.float32)
        combined = np.maximum(
            soft.astype(np.float32), wing_soft.astype(np.float32) * fade
        )
        blend = (combined / 255.0) * alpha
        patch = buffer[py0:py1, px0:px1]
        patch *= (1.0 - blend)[..., None]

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
        center_y = float(rows.mean())
        ring = max(
            float(max(cols.max() - cols.min(), rows.max() - rows.min())) * 0.75, 24.0
        )
        for index in range(count):
            angle = float(self.rng.uniform(0.0, 2.0 * math.pi))
            distance = ring * float(self.rng.uniform(0.9, 1.4))
            x = center_x + math.cos(angle) * distance
            y = center_y + math.sin(angle) * distance
            self._spawn_toward(x, y, center_x, center_y)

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