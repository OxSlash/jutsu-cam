from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np

from jutsucam.effects.sprites import mip_chain

FRAMES = 24
RES = 256
X_MIN = -1.3
X_MAX = 0.75
Y_MAX = 1.45
MIP_LEVELS = 4
SHIFT = 4


def _pixels(points) -> np.ndarray:
    data = np.asarray(points, np.float64)
    out = np.empty_like(data)
    out[:, 0] = (data[:, 0] - X_MIN) * RES
    out[:, 1] = (data[:, 1] + Y_MAX) * RES
    return np.round(out * (1 << SHIFT)).astype(np.int32)


def _bezier(a, b, c, t: float) -> np.ndarray:
    a, b, c = np.array(a), np.array(b), np.array(c)
    return (1 - t) ** 2 * a + 2 * (1 - t) * t * b + t**2 * c


def _blade(root, tip, width: float) -> list[np.ndarray]:
    root = np.asarray(root, np.float64)
    tip = np.asarray(tip, np.float64)
    axis = tip - root
    length = max(float(np.hypot(*axis)), 1e-6)
    normal = np.array([-axis[1], axis[0]]) / length * width
    return [
        root + normal * 0.5,
        root + axis * 0.35 + normal,
        root + axis * 0.75 + normal * 0.75,
        tip,
        root + axis * 0.75 - normal * 0.55,
        root + axis * 0.35 - normal * 0.8,
        root - normal * 0.5,
    ]


class _Layer:
    def __init__(self) -> None:
        shape = (int(2 * Y_MAX * RES), int((X_MAX - X_MIN) * RES))
        self.shade = np.zeros(shape, np.uint8)
        self.alpha = np.zeros(shape, np.uint8)

    def poly(self, points, shade: int, alpha: int) -> None:
        data = [_pixels(points)]
        cv2.fillPoly(self.shade, data, shade, cv2.LINE_AA, SHIFT)
        cv2.fillPoly(self.alpha, data, alpha, cv2.LINE_AA, SHIFT)

    def feather(self, root, tip, width: float, shade: int, alpha: int) -> None:
        self.poly(_blade(root, tip, width), shade, alpha)
        start = np.asarray(root, np.float64)
        end = start + (np.asarray(tip, np.float64) - start) * 0.82
        cv2.polylines(
            self.shade,
            [_pixels([start, end])],
            False,
            min(shade + 38, 255),
            2,
            cv2.LINE_AA,
            SHIFT,
        )


def _wing(layer: _Layer, side: float, phase: float) -> None:
    lift = math.sin(phase)
    spread = 0.74 + 0.26 * lift
    fold = 0.10 * math.cos(phase)
    shoulder = (0.16, side * 0.07)
    wrist = (0.20 - fold, side * 0.66 * spread)
    end = (-0.46 - fold * 1.8, side * 0.98 * spread)
    for i in range(7):
        t = i / 6.0
        root = _bezier(wrist, (0.04 - fold, side * 0.96 * spread), end, 0.15 + 0.85 * t)
        length = 0.46 + 0.16 * math.sin(math.pi * t)
        angle = math.radians(108.0 + 68.0 * t + 8.0 * fold)
        tip = root + length * np.array([math.cos(angle), side * math.sin(angle)])
        layer.feather(root, tip, 0.042, 22 + 6 * (i % 2), 175)
    for i in range(9):
        t = i / 8.0
        root = _bezier(shoulder, (0.24 - fold, side * 0.36 * spread), wrist, t)
        tip = root + np.array([-0.50 - 0.10 * t - 0.035 * (i % 3), side * 0.12 * t])
        layer.feather(root, tip, 0.07, 30 + 8 * (i % 2), 190)
    arm = [
        _bezier(shoulder, (0.26 - fold, side * 0.36 * spread), wrist, t)
        for t in np.linspace(0.0, 1.0, 10)
    ]
    hand = [
        _bezier(wrist, (0.04 - fold, side * 0.96 * spread), end, t)
        for t in np.linspace(0.0, 0.8, 10)
    ]
    lower = [
        p + np.array([-0.24 + 0.12 * i / 19.0, 0.0]) for i, p in enumerate(arm + hand)
    ]
    layer.poly(arm + hand + lower[::-1], 16, 246)
    for i in range(10):
        t = i / 9.0
        root = _bezier(shoulder, (0.26 - fold, side * 0.36 * spread), wrist, t)
        layer.feather(
            root + np.array([-0.03, 0.0]),
            root + np.array([-0.27, side * 0.04]),
            0.038,
            34,
            250,
        )
    cv2.polylines(
        layer.shade,
        [_pixels(arm + hand)],
        False,
        120,
        3,
        cv2.LINE_AA,
        SHIFT,
    )


def _body(layer: _Layer, phase: float) -> None:
    sway = 0.02 * math.sin(phase * 1.0)
    for i in range(7):
        side = (i - 3) / 3.0
        layer.feather(
            (-0.18, side * 0.05),
            (-0.72 + 0.08 * abs(side), side * 0.22 + sway),
            0.055,
            20 + 6 * (i % 2),
            240,
        )
    body = [
        (-0.30, 0.0),
        (-0.20, 0.09),
        (0.02, 0.135),
        (0.20, 0.11),
        (0.31, 0.085),
        (0.42, 0.07),
        (0.46, 0.0),
        (0.42, -0.07),
        (0.31, -0.085),
        (0.20, -0.11),
        (0.02, -0.135),
        (-0.20, -0.09),
    ]
    layer.poly(body, 14, 255)
    head = [
        (0.34 + 0.11 * math.cos(a), 0.092 * math.sin(a))
        for a in np.linspace(0.0, 2.0 * math.pi, 24)
    ]
    layer.poly(head, 17, 255)
    for i in range(5):
        x = 0.16 - i * 0.08
        for side in (-1.0, 1.0):
            layer.feather((x, side * 0.035), (x - 0.13, side * 0.07), 0.018, 30, 255)
    layer.poly(
        [(0.42, 0.048), (0.55, 0.022), (0.65, 0.0), (0.55, -0.016), (0.42, -0.044)],
        48,
        255,
    )
    cv2.polylines(
        layer.shade,
        [_pixels([(0.44, 0.004), (0.60, 0.002)])],
        False,
        140,
        2,
        cv2.LINE_AA,
        SHIFT,
    )
    for side in (-1.0, 1.0):
        cv2.circle(
            layer.shade,
            tuple(int(v) for v in _pixels([(0.385, side * 0.045)])[0]),
            int(0.012 * RES * (1 << SHIFT)),
            200,
            -1,
            cv2.LINE_AA,
            SHIFT,
        )


def _render_frame(index: int) -> np.ndarray:
    phase = 2.0 * math.pi * index / FRAMES
    layer = _Layer()
    _wing(layer, 1.0, phase)
    _wing(layer, -1.0, phase)
    _body(layer, phase)
    shade = cv2.GaussianBlur(layer.shade, (3, 3), 0)
    alpha = cv2.GaussianBlur(layer.alpha, (11, 11), 0)
    head = int((0.22 - X_MIN) * RES)
    alpha[:, head:] = cv2.GaussianBlur(layer.alpha[:, head:], (3, 3), 0)
    return cv2.merge([shade, alpha, np.zeros_like(alpha)])


@lru_cache(maxsize=1)
def crow_frames() -> tuple[list[np.ndarray], ...]:
    return tuple(mip_chain(_render_frame(i), MIP_LEVELS) for i in range(FRAMES))