from __future__ import annotations

import math

import cv2
import mediapipe as mp
import numpy as np


STRAIGHT_MIN_DEG = 150.0
FOLDED_MAX_DEG = 100.0
WRIST_DISTANCE_MAX = 0.35
WRIST_Y_MIN = 0.35
FINGER_SPECS = (
    (5, 6, 8, True),
    (9, 10, 12, True),
    (13, 14, 16, False),
    (17, 18, 20, False),
)


def finger_angle_deg(
    hand: list[tuple[float, float, float]], mcp: int, pip: int, tip: int
) -> float:
    ax = hand[mcp][0] - hand[pip][0]
    ay = hand[mcp][1] - hand[pip][1]
    bx = hand[tip][0] - hand[pip][0]
    by = hand[tip][1] - hand[pip][1]
    norm_a = math.hypot(ax, ay)
    norm_b = math.hypot(bx, by)
    if norm_a == 0.0 or norm_b == 0.0:
        return 180.0
    cosine = (ax * bx + ay * by) / (norm_a * norm_b)
    cosine = max(-1.0, min(1.0, cosine))
    return math.degrees(math.acos(cosine))


def hand_is_seal(hand: list[tuple[float, float, float]]) -> bool:
    if len(hand) < 21:
        return False
    wrist_y = hand[0][1]
    if hand[8][1] >= wrist_y or hand[12][1] >= wrist_y:
        return False
    for mcp, pip, tip, straight in FINGER_SPECS:
        angle = finger_angle_deg(hand, mcp, pip, tip)
        if straight and angle < STRAIGHT_MIN_DEG:
            return False
        if not straight and angle > FOLDED_MAX_DEG:
            return False
    return True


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
    if distance >= WRIST_DISTANCE_MAX:
        return False
    if wrist_a[1] <= WRIST_Y_MIN or wrist_b[1] <= WRIST_Y_MIN:
        return False
    return hand_is_seal(first) and hand_is_seal(second)


class SealDetector:
    def __init__(self, model_path: str, confidence_min: float = 0.6) -> None:
        self._confidence_min = float(confidence_min)
        self.last_hands: list[list[tuple[float, float, float]]] = []
        self.last_seal = False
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
        self.last_hands = hands
        self.last_seal = is_seal_pose(hands, self._confidence_min)
        return self.last_seal

    def close(self) -> None:
        self._landmarker.close()
