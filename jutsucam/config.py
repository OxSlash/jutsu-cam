from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.toml"


@dataclass
class Config:
    gesture_hold_ms: int = 600
    gesture_confidence_min: float = 0.6
    gesture_release_grace_ms: int = 120
    charge_duration_ms: int = 900
    feather_count: int = 220
    feather_size_min: int = 6
    feather_size_max: int = 14
    crow_count: int = 32
    crow_size_min: int = 20
    crow_size_max: int = 64
    vanish_ms: int = 800
    appear_ms: int = 600
    camera_index: int = 0
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30
    camera_process_scale: float = 0.5
    hotkey_global: str = "ctrl+shift+j"
    calibration_frames: int = 45
    cleanplate_path: str = "cleanplate.npy"
    motion_cancel_threshold: float = 12.0
    motion_cancel_enabled: bool = False
    person_fraction_max: float = 0.05
    show_landmarks: bool = False


def _section(data: dict, name: str) -> dict:
    value = data.get(name, {})
    return value if isinstance(value, dict) else {}


def load_config(path: str | None = None) -> Config:
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not cfg_path.is_file():
        return Config()

    with cfg_path.open("rb") as f:
        data = tomllib.load(f)

    overrides: dict[str, object] = {}

    gesture = _section(data, "gesture")
    if "hold_ms" in gesture:
        overrides["gesture_hold_ms"] = int(gesture["hold_ms"])
    if "confidence_min" in gesture:
        overrides["gesture_confidence_min"] = float(gesture["confidence_min"])
    if "release_grace_ms" in gesture:
        overrides["gesture_release_grace_ms"] = int(gesture["release_grace_ms"])

    charge = _section(data, "charge")
    if "duration_ms" in charge:
        overrides["charge_duration_ms"] = int(charge["duration_ms"])

    effect = _section(data, "effect")
    if "vanish_ms" in effect:
        overrides["vanish_ms"] = int(effect["vanish_ms"])
    if "appear_ms" in effect:
        overrides["appear_ms"] = int(effect["appear_ms"])
    feather = _section(effect, "feather")
    if "count" in feather:
        overrides["feather_count"] = int(feather["count"])
    if "size" in feather:
        size = feather["size"]
        if isinstance(size, (list, tuple)) and len(size) == 2:
            overrides["feather_size_min"] = int(size[0])
            overrides["feather_size_max"] = int(size[1])
    crow = _section(effect, "crow")
    if "count" in crow:
        overrides["crow_count"] = int(crow["count"])
    if "size" in crow:
        size = crow["size"]
        if isinstance(size, (list, tuple)) and len(size) == 2:
            overrides["crow_size_min"] = int(size[0])
            overrides["crow_size_max"] = int(size[1])

    camera = _section(data, "camera")
    if "index" in camera:
        overrides["camera_index"] = int(camera["index"])
    if "width" in camera:
        overrides["camera_width"] = int(camera["width"])
    if "height" in camera:
        overrides["camera_height"] = int(camera["height"])
    if "fps" in camera:
        overrides["camera_fps"] = int(camera["fps"])
    if "process_scale" in camera:
        overrides["camera_process_scale"] = float(camera["process_scale"])

    hotkey = _section(data, "hotkey")
    if "global" in hotkey:
        overrides["hotkey_global"] = str(hotkey["global"])

    cleanplate = _section(data, "cleanplate")
    if "calibration_frames" in cleanplate:
        overrides["calibration_frames"] = int(cleanplate["calibration_frames"])
    if "path" in cleanplate:
        overrides["cleanplate_path"] = str(cleanplate["path"])
    if "motion_cancel_threshold" in cleanplate:
        overrides["motion_cancel_threshold"] = float(
            cleanplate["motion_cancel_threshold"]
        )
    if "motion_cancel_enabled" in cleanplate:
        overrides["motion_cancel_enabled"] = bool(
            cleanplate["motion_cancel_enabled"]
        )
    if "person_fraction_max" in cleanplate:
        overrides["person_fraction_max"] = float(cleanplate["person_fraction_max"])

    dev = _section(data, "dev")
    if "show_landmarks" in dev:
        overrides["show_landmarks"] = bool(dev["show_landmarks"])

    return Config(**overrides)
