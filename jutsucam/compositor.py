from __future__ import annotations

import cv2
import numpy as np

SOFT_EDGE_KERNEL = 5


class Compositor:
    def __init__(self, plate: np.ndarray) -> None:
        self.plate = plate

    def compose(
        self, frame_bgr: np.ndarray, mask: np.ndarray, dissolve: float
    ) -> np.ndarray:
        dissolve = float(np.clip(dissolve, 0.0, 1.0))
        frame = frame_bgr.astype(np.float32, copy=True)
        if dissolve <= 0.0:
            return np.clip(frame, 0.0, 255.0).astype(np.uint8)
        alpha = self._alpha(mask, frame_bgr.shape[:2]) * dissolve
        plate = self._plate_for(frame_bgr.shape).astype(np.float32)
        blended = frame + (plate - frame) * alpha[..., None]
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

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
                m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
            )
        m = m.astype(np.uint8)
        soft = cv2.GaussianBlur(
            m, (SOFT_EDGE_KERNEL, SOFT_EDGE_KERNEL), sigmaX=0.0
        )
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
