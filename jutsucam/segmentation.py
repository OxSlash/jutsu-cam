from __future__ import annotations

import cv2
import mediapipe as mp
import numpy as np


def person_from_category(category: np.ndarray) -> np.ndarray:
    person = category.reshape(category.shape[0], category.shape[1]) < 128
    return (person * 255).astype(np.uint8)


class PersonSegmenter:
    def __init__(self, model_path: str) -> None:
        options = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            output_category_mask=True,
            output_confidence_masks=False,
        )
        self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)

    def segment(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._segmenter.segment_for_video(image, timestamp_ms)
        return person_from_category(result.category_mask.numpy_view())

    def close(self) -> None:
        self._segmenter.close()


class MaskSmoother:
    def __init__(self, ema_alpha: float = 0.5) -> None:
        self._alpha = float(ema_alpha)
        self._kernel = np.ones((5, 5), np.uint8)
        self._accum: np.ndarray | None = None

    def update(self, mask: np.ndarray) -> np.ndarray:
        values = mask.astype(np.float32)
        if self._accum is None:
            self._accum = values
        else:
            self._accum = self._alpha * values + (1.0 - self._alpha) * self._accum
        opened = cv2.morphologyEx(self._accum, cv2.MORPH_OPEN, self._kernel)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, self._kernel)
        return np.clip(np.rint(closed), 0.0, 255.0).astype(np.uint8)


def downscale_mask(mask: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
