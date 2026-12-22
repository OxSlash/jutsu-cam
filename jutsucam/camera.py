from __future__ import annotations

import sys
import threading

import cv2
import numpy as np

READ_TIMEOUT_S = 2.0


def open_capture(index: int, width: int, height: int, fps: int) -> cv2.VideoCapture:
    if sys.platform == "win32":
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(index)
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, fps)
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return capture


class ThreadedCapture:
    def __init__(self, capture) -> None:
        self._capture = capture
        self._condition = threading.Condition()
        self._frame: np.ndarray | None = None
        self._sequence = 0
        self._consumed = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self._capture.read()
            with self._condition:
                if not ok:
                    self._running = False
                else:
                    self._frame = frame
                    self._sequence += 1
                self._condition.notify_all()

    def read(self) -> tuple[bool, np.ndarray | None]:
        with self._condition:
            self._condition.wait_for(
                lambda: self._sequence > self._consumed or not self._running,
                timeout=READ_TIMEOUT_S,
            )
            if self._sequence <= self._consumed:
                return False, None
            self._consumed = self._sequence
            return True, self._frame

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=READ_TIMEOUT_S)
        self._capture.release()