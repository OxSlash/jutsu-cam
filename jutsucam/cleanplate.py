from __future__ import annotations

from pathlib import Path

import numpy as np


def person_fraction(mask: np.ndarray) -> float:
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m.reshape(m.shape[0], m.shape[1])
    person = m > 0
    return float(person.sum()) / float(person.size)


def capture_cleanplate(frames: list[np.ndarray]) -> np.ndarray:
    stacked = list(frames)
    if not stacked:
        raise ValueError("capture_cleanplate requires at least one frame")
    return np.median(np.stack(stacked), axis=0).astype(np.uint8)


def save_cleanplate(plate: np.ndarray, path: str) -> None:
    np.save(path, np.asarray(plate))


def load_cleanplate(path: str) -> np.ndarray | None:
    if not Path(path).is_file():
        return None
    try:
        return np.load(path, allow_pickle=False)
    except (FileNotFoundError, ValueError):
        return None


def scene_shifted(
    plate: np.ndarray, frame: np.ndarray, person_mask: np.ndarray, threshold: float
) -> bool:
    mask = np.asarray(person_mask)
    if mask.ndim == 3:
        mask = mask.reshape(mask.shape[0], mask.shape[1])
    background = mask == 0
    if not bool(background.any()):
        return False
    diff = np.abs(plate.astype(np.int16) - frame.astype(np.int16)).mean(axis=2)
    return float(diff[background].mean()) > threshold


class PlateRecorder:
    def __init__(self, required_frames: int, fraction_max: float) -> None:
        self.required_frames = max(int(required_frames), 1)
        self.fraction_max = float(fraction_max)
        self._frames: list[np.ndarray] = []

    @property
    def status(self) -> str:
        if len(self._frames) >= self.required_frames:
            return "SELESAI"
        if self._frames:
            return "MEREKAM"
        return "MENUNGGU"

    def update(self, frame_bgr: np.ndarray, fraction: float) -> str:
        if float(fraction) >= self.fraction_max:
            self._frames.clear()
            return self.status
        self._frames.append(frame_bgr)
        return self.status

    def plate(self) -> np.ndarray | None:
        if len(self._frames) < self.required_frames:
            return None
        return capture_cleanplate(self._frames)
