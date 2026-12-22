from __future__ import annotations

import math

import cv2
import numpy as np


def blit(
    frame: np.ndarray,
    sprite: np.ndarray,
    matrix: np.ndarray,
    alpha: float,
    tint: tuple[float, float, float],
) -> None:
    height, width = frame.shape[0], frame.shape[1]
    src_h, src_w = sprite.shape[0], sprite.shape[1]
    corners = np.array(
        [[0, 0, 1], [src_w, 0, 1], [0, src_h, 1], [src_w, src_h, 1]], np.float64
    )
    mapped = corners @ matrix.T
    x0 = max(int(math.floor(mapped[:, 0].min())), 0)
    y0 = max(int(math.floor(mapped[:, 1].min())), 0)
    x1 = min(int(math.ceil(mapped[:, 0].max())) + 1, width)
    y1 = min(int(math.ceil(mapped[:, 1].max())) + 1, height)
    if x1 <= x0 or y1 <= y0:
        return
    local = matrix.copy()
    local[0, 2] -= x0
    local[1, 2] -= y0
    warped = cv2.warpAffine(
        sprite, local, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR
    ).astype(np.float32)
    opacity = warped[..., 1] * (alpha / 255.0)
    shade = warped[..., 0] / 255.0
    patch = frame[y0:y1, x0:x1].astype(np.float32)
    patch *= (1.0 - opacity)[..., None]
    patch += (shade * opacity)[..., None] * np.array(tint, np.float32)
    frame[y0:y1, x0:x1] = np.clip(patch + 0.5, 0.0, 255.0).astype(np.uint8)


def mip_chain(sprite: np.ndarray, levels: int) -> list[np.ndarray]:
    chain = [sprite]
    for _ in range(levels - 1):
        previous = chain[-1]
        chain.append(
            cv2.resize(
                previous,
                (max(previous.shape[1] // 2, 1), max(previous.shape[0] // 2, 1)),
                interpolation=cv2.INTER_AREA,
            )
        )
    return chain