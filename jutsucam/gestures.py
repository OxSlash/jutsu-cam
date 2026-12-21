from __future__ import annotations

import math

import cv2
import mediapipe as mp
import numpy as np


def is_seal_pose(
    hands: list[list[tuple[float, float, float]]], confidence_min: float
) -> bool:
    if len(hands) < 2:
        return False
    first = hands[0]
    second = hands[1]
    if not first or not second:
        return False
    wrist_a = first[0]
    wrist_b = second[0]
    distance = math.hypot(wrist_b[0] - wrist_a[0], wrist_b[1] - wrist_a[1])
    return distance < 0.35 and wrist_a[1] > 0.35 and wrist_b[1] > 0.35


class SealDetector:
    def __init__(self, model_path: str, confidence_min: float = 0.6) -> None:
        self._confidence_min = float(confidence_min)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=self._confidence_min,
            min_hand_presence_confidence=self._confidence_min,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> bool:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        hands = [
            [(landmark.x, landmark.y, landmark.z) for landmark in hand]
            for hand in result.hand_landmarks
        ]
        return is_seal_pose(hands, self._confidence_min)

    def close(self) -> None:
        self._landmarker.close()
