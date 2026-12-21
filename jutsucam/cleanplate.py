from __future__ import annotations

from pathlib import Path

import numpy as np

PERSON_FRACTION_MAX = 0.05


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


def is_clean_plate_valid(frame: np.ndarray, segmenter, now_ms: int) -> bool:
    mask = segmenter.segment(frame, now_ms)
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m.reshape(m.shape[0], m.shape[1])
    person = m > 0
    fraction = float(person.sum()) / float(person.size)
    return fraction < PERSON_FRACTION_MAX
