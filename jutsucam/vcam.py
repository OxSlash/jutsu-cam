from __future__ import annotations

import numpy as np
import pyvirtualcam


class VirtualCam:
    def __init__(self, width: int, height: int, fps: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self._cam = None
        try:
            self._cam = pyvirtualcam.Camera(
                self.width,
                self.height,
                self.fps,
                fmt=pyvirtualcam.PixelFormat.BGR,
            )
        except Exception as exc:
            raise RuntimeError(
                "OBS Virtual Camera tidak ditemukan. "
                "Pastikan OBS Studio terpasang dan virtual camera-nya aktif "
                f"(atau jalankan dengan --no-vcam). Detail: {exc}"
            ) from exc

    @property
    def device(self) -> str:
        if self._cam is None:
            return ""
        return str(getattr(self._cam, "device", "OBS Virtual Camera"))

    def send(self, frame_bgr: np.ndarray) -> None:
        if self._cam is None:
            return
        self._cam.send(frame_bgr)

    def sleep_until_next_frame(self) -> None:
        if self._cam is None:
            return
        self._cam.sleep_until_next_frame()

    def close(self) -> None:
        if self._cam is not None:
            self._cam.close()
            self._cam = None

    def __enter__(self) -> "VirtualCam":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
