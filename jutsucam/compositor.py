from __future__ import annotations

import cv2
import numpy as np

SOFT_EDGE_KERNEL = 5
DILATE_KERNEL = 5
MASK_FULL_AT = 0.55
PLATE_FROM = 0.7
REVEAL_FROM = 0.6


class Compositor:
    def __init__(self, plate: np.ndarray) -> None:
        self.plate = plate

    def vanish(
        self, frame_bgr: np.ndarray, mask: np.ndarray, progress: float
    ) -> np.ndarray:
        dissolved = self.compose(frame_bgr, mask, _ramp(progress, 0.0, MASK_FULL_AT))
        cleared = _ramp(progress, PLATE_FROM, 1.0)
        if cleared <= 0.0:
            return dissolved
        plate = self._plate_for(frame_bgr.shape).astype(np.uint8)
        return cv2.addWeighted(dissolved, 1.0 - cleared, plate, cleared, 0.0)

    def clean(self, frame_bgr: np.ndarray) -> np.ndarray:
        return self._plate_for(frame_bgr.shape).astype(np.uint8).copy()

    def reveal(self, frame_bgr: np.ndarray, progress: float) -> np.ndarray:
        visible = _ramp(progress, REVEAL_FROM, 1.0)
        plate = self._plate_for(frame_bgr.shape).astype(np.uint8)
        return cv2.addWeighted(frame_bgr, visible, plate, 1.0 - visible, 0.0)

    def compose(
        self, frame_bgr: np.ndarray, mask: np.ndarray, dissolve: float
    ) -> np.ndarray:
        dissolve = float(np.clip(dissolve, 0.0, 1.0))
        if dissolve <= 0.0:
            return frame_bgr.copy()
        alpha = self._alpha(mask, frame_bgr.shape[:2]) * dissolve
        plate = self._plate_for(frame_bgr.shape).astype(np.uint8)
        return cv2.blendLinear(frame_bgr, plate, 1.0 - alpha, alpha)

    def hidden_frame(
        self, frame_bgr: np.ndarray, plate: np.ndarray, mask: np.ndarray
    ) -> np.ndarray:
        frame = frame_bgr.astype(np.float32, copy=True)
        alpha = self._alpha(mask, frame_bgr.shape[:2])
        plate_f = plate.astype(np.float32)
        blended = frame + (plate_f - frame) * alpha[..., None]
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    def _alpha(self, mask: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[:, :, 0]
        if m.shape != shape:
            m = cv2.resize(
                m.astype(np.uint8),
                (shape[1], shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        m = m.astype(np.uint8)
        grown = cv2.dilate(m, np.ones((DILATE_KERNEL, DILATE_KERNEL), np.uint8))
        soft = cv2.GaussianBlur(grown, (SOFT_EDGE_KERNEL, SOFT_EDGE_KERNEL), sigmaX=0.0)
        return soft.astype(np.float32) / 255.0

    def _plate_for(self, shape: tuple[int, ...]) -> np.ndarray:
        plate = np.asarray(self.plate)
        if plate.shape == shape:
            return plate
        return cv2.resize(
            plate.astype(np.uint8),
            (shape[1], shape[0]),
            interpolation=cv2.INTER_LINEAR,
        )


def _ramp(value: float, start: float, end: float) -> float:
    fraction = float(np.clip((value - start) / (end - start), 0.0, 1.0))
    return fraction * fraction * (3.0 - 2.0 * fraction)