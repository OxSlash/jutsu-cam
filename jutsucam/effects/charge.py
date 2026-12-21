from __future__ import annotations

import math

import numpy as np

RED_TARGET = np.array([60.0, 20.0, 255.0], np.float32)
MAX_ALPHA = 0.35
FLICKER_RATE_S = 47.0
FLICKER_AMOUNT = 0.08


def render_charge_flick(frame_bgr: np.ndarray, progress: float) -> np.ndarray:
    if frame_bgr.ndim != 3:
        return frame_bgr
    progress = float(np.clip(float(progress), 0.0, 1.0))
    if progress <= 0.0:
        return frame_bgr.copy()
    flicker = 1.0 - FLICKER_AMOUNT * (0.5 + 0.5 * math.sin(FLICKER_RATE_S * progress))
    strength = MAX_ALPHA * progress * flicker
    buffer = frame_bgr.astype(np.float32, copy=True)
    buffer += (RED_TARGET - buffer) * strength
    return np.clip(buffer, 0.0, 255.0).astype(np.uint8)
