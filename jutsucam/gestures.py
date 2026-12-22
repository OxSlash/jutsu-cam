from __future__ import annotations

import math
import threading

import cv2
import mediapipe as mp
import numpy as np

WRIST_DISTANCE_MAX = 0.35
WRIST_Y_MIN = 0.35
SINGLE_WRIST_Y_MIN = 0.5
SINGLE_CENTER_MIN = 0.3
SINGLE_CENTER_MAX = 0.7
SINGLE_UPRIGHT_RATIO = 0.3
INDEX_STRAIGHT_MIN = 1.8
OTHER_FOLDED_MAX = 1.25
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
RING_TIP = 16
PINKY_TIP = 20


def hand_reach_ratios(
    hand: list[tuple[float, float, float]],
) -> tuple[float, float, float]:
    wrist = hand[0]
    palm = math.hypot(hand[MIDDLE_MCP][0] - wrist[0], hand[MIDDLE_MCP][1] - wrist[1])
    if palm <= 0.0:
        return (0.0, 0.0, 0.0)
    index = math.hypot(hand[INDEX_TIP][0] - wrist[0], hand[INDEX_TIP][1] - wrist[1])
    ring = math.hypot(hand[RING_TIP][0] - wrist[0], hand[RING_TIP][1] - wrist[1])
    pinky = math.hypot(hand[PINKY_TIP][0] - wrist[0], hand[PINKY_TIP][1] - wrist[1])
    return (index / palm, ring / palm, pinky / palm)


def hand_is_seal(hand: list[tuple[float, float, float]]) -> bool:
    if len(hand) < 21:
        return False
    wrist_y = hand[0][1]
    if hand[INDEX_TIP][1] >= wrist_y:
        return False
    index, ring, pinky = hand_reach_ratios(hand)
    if index < INDEX_STRAIGHT_MIN:
        return False
    if ring > OTHER_FOLDED_MAX or pinky > OTHER_FOLDED_MAX:
        return False
    return True


def is_upright_index(hand: list[tuple[float, float, float]]) -> bool:
    wrist = hand[0]
    tip = hand[INDEX_TIP]
    dx = abs(tip[0] - wrist[0])
    dy = wrist[1] - tip[1]
    if dy <= 0.0:
        return False
    return dy > dx * SINGLE_UPRIGHT_RATIO


def single_hand_is_seal(hand: list[tuple[float, float, float]]) -> bool:
    if not hand_is_seal(hand):
        return False
    wrist = hand[0]
    if wrist[1] <= SINGLE_WRIST_Y_MIN:
        return False
    if not (SINGLE_CENTER_MIN <= wrist[0] <= SINGLE_CENTER_MAX):
        return False
    return is_upright_index(hand)


def is_seal_pose(
    hands: list[list[tuple[float, float, float]]], confidence_min: float
) -> bool:
    if not hands:
        return False
    if len(hands) == 1:
        return single_hand_is_seal(hands[0])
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


class AsyncSealDetector:
    def __init__(self, detector, width: int = 640) -> None:
        self._detector = detector
        self._width = int(width)
        self._condition = threading.Condition()
        self._pending = None
        self._seal = False
        self._error: Exception | None = None
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @property
    def last_hands(self) -> list[list[tuple[float, float, float]]]:
        return self._detector.last_hands

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> bool:
        with self._condition:
            if self._error is not None:
                raise self._error
            self._pending = (frame_bgr, timestamp_ms)
            self._condition.notify()
            return self._seal

    def _loop(self) -> None:
        last_ms = -1
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._pending is not None or not self._running
                )
                if not self._running:
                    return
                frame, timestamp_ms = self._pending
                self._pending = None
            try:
                height, width = frame.shape[0], frame.shape[1]
                if width > self._width:
                    frame = cv2.resize(
                        frame,
                        (self._width, max(height * self._width // width, 1)),
                        interpolation=cv2.INTER_AREA,
                    )
                last_ms = max(timestamp_ms, last_ms + 1)
                seal = self._detector.detect(frame, last_ms)
            except Exception as exc:
                with self._condition:
                    self._error = exc
                return
            with self._condition:
                self._seal = seal

    def close(self) -> None:
        with self._condition:
            self._running = False
            self._condition.notify()
        self._thread.join(timeout=2.0)
        self._detector.close()