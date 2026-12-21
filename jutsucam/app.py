from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from jutsucam.cleanplate import (
    capture_cleanplate,
    is_clean_plate_valid,
    load_cleanplate,
    save_cleanplate,
    scene_shifted,
)
from jutsucam.compositor import Compositor
from jutsucam.config import Config
from jutsucam.effects.charge import render_charge_flick
from jutsucam.effects.feathers import FeatherSystem
from jutsucam.gestures import SealDetector
from jutsucam.hotkey import GlobalHotkey
from jutsucam.preview import close_window, render_preview, show
from jutsucam.segmentation import MaskSmoother, PersonSegmenter
from jutsucam.state import JutsuState, StateMachine
from jutsucam.vcam import VirtualCam

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = REPO_ROOT / "models"
HAND_MODEL = "hand_landmarker.task"
SEGMENTER_MODEL = "selfie_segmenter_landscape.tflite"
SCENE_CHECK_EVERY = 5
CALIBRATION_RETRIES = 3
CALIBRATION_COUNTDOWN_S = 3


class JutsuCamApp:
    def __init__(
        self,
        cfg: Config,
        enable_vcam: bool = True,
        plate: np.ndarray | None = None,
        segmenter=None,
    ) -> None:
        self.cfg = cfg
        self.enable_vcam = enable_vcam
        self.model_dir = str(MODELS_DIR)
        self.plate = plate
        self.segmenter = segmenter
        self._injected_segmenter = segmenter is not None
        self._smoother = MaskSmoother()
        self._compositor = Compositor(plate) if plate is not None else None
        self._feathers: FeatherSystem | None = None
        self._last_now_ms: int | None = None
        self._spawned = False
        self._hidden_frames = 0
        self._vcam: VirtualCam | None = None
        self._detector: SealDetector | None = None
        self._hotkey: GlobalHotkey | None = None
        self._capture: cv2.VideoCapture | None = None
        self.state_machine = StateMachine(
            hold_ms=cfg.gesture_hold_ms,
            charge_ms=cfg.charge_duration_ms,
            release_grace_ms=cfg.gesture_release_grace_ms,
            vanish_ms=cfg.vanish_ms,
            appear_ms=cfg.appear_ms,
        )

    def process_frame(self, frame_bgr: np.ndarray, now_ms: int, seal: bool) -> np.ndarray:
        state = self.state_machine.update(now_ms, seal)
        dt_ms = 16 if self._last_now_ms is None else max(now_ms - self._last_now_ms, 0)
        self._last_now_ms = now_ms

        if state is JutsuState.NORMAL:
            self._spawned = False
            self._hidden_frames = 0
            return frame_bgr

        if state is JutsuState.CHARGING:
            return render_charge_flick(frame_bgr, self.state_machine.progress)

        mask = self._mask_for(frame_bgr, now_ms)

        if state is JutsuState.VANISHING:
            if not self._spawned:
                self._ensure_feathers(frame_bgr)
                self._feathers.spawn_from_mask(mask)
                self._spawned = True
            out = self._compositor.compose(frame_bgr, mask, self.state_machine.progress)
            return self._render_feathers(out, dt_ms)

        if state is JutsuState.HIDDEN:
            out = self._compositor.hidden_frame(frame_bgr, self.plate, mask)
            out = self._render_feathers(out, dt_ms)
            self._hidden_frames += 1
            if self._hidden_frames % SCENE_CHECK_EVERY == 0 and scene_shifted(
                self.plate, frame_bgr, mask, self.cfg.motion_cancel_threshold
            ):
                self.state_machine.cancel_scene(now_ms)
            return out

        out = self._compositor.compose(
            frame_bgr, mask, 1.0 - self.state_machine.progress
        )
        return self._render_feathers(out, dt_ms)

    def _mask_for(self, frame_bgr: np.ndarray, now_ms: int) -> np.ndarray:
        if self.segmenter is None:
            model_path = Path(self.model_dir) / SEGMENTER_MODEL
            if not model_path.is_file():
                raise RuntimeError(
                    f"Model segmenter tidak ditemukan di {model_path}. "
                    "Jalankan: python scripts/download_models.py"
                )
            self.segmenter = PersonSegmenter(str(model_path))
        scale = float(self.cfg.camera_process_scale)
        height, width = frame_bgr.shape[0], frame_bgr.shape[1]
        if 0.0 < scale < 1.0:
            proc_w = max(int(width * scale), 1)
            proc_h = max(int(height * scale), 1)
            proc = cv2.resize(
                frame_bgr, (proc_w, proc_h), interpolation=cv2.INTER_AREA
            )
        else:
            proc = frame_bgr
        raw = self.segmenter.segment(proc, now_ms)
        smoothed = self._smoother.update(raw)
        if proc is not frame_bgr:
            smoothed = cv2.resize(
                smoothed, (width, height), interpolation=cv2.INTER_NEAREST
            )
        return smoothed

    def _ensure_feathers(self, frame_bgr: np.ndarray) -> None:
        if self._feathers is not None:
            return
        height, width = frame_bgr.shape[0], frame_bgr.shape[1]
        self._feathers = FeatherSystem(
            count=self.cfg.feather_count,
            size_min=self.cfg.feather_size_min,
            size_max=self.cfg.feather_size_max,
            width=width,
            height=height,
        )

    def _render_feathers(self, frame_bgr: np.ndarray, dt_ms: int) -> np.ndarray:
        if self._feathers is None:
            return frame_bgr
        self._feathers.update(dt_ms)
        return self._feathers.render(frame_bgr)

    def calibrate(self) -> None:
        owns_capture = False
        if self._capture is None:
            capture = cv2.VideoCapture(self.cfg.camera_index)
            if not capture.isOpened():
                raise RuntimeError(
                    f"Kamera index {self.cfg.camera_index} tidak bisa dibuka. "
                    "Cek kabel/permission kamera atau ganti camera.index di config.toml."
                )
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
            self._capture = capture
            owns_capture = True
        try:
            self._calibrate_loop()
        finally:
            if owns_capture and self._capture is not None:
                self._capture.release()
                self._capture = None

    def _calibrate_loop(self) -> None:
        for attempt in range(CALIBRATION_RETRIES):
            print(
                f"Mohon melangkah keluar frame selama ±2 detik... "
                f"(percobaan {attempt + 1}/{CALIBRATION_RETRIES})"
            )
            for remaining in range(CALIBRATION_COUNTDOWN_S, 0, -1):
                print(f"  mulai dalam {remaining}...")
                time.sleep(1.0)
            frames = self._grab_frames(self.cfg.calibration_frames)
            if not frames:
                print("Kamera tidak mengembalikan frame; kalibrasi dibatalkan.")
                return
            plate = capture_cleanplate(frames)
            segmenter = PersonSegmenter(str(Path(self.model_dir) / SEGMENTER_MODEL))
            try:
                valid = is_clean_plate_valid(plate, segmenter, 0)
            finally:
                segmenter.close()
            if not valid:
                print("Masih ada orang di frame. Ulangi dan pastikan frame kosong.")
                continue
            save_cleanplate(plate, self.cfg.cleanplate_path)
            self.plate = plate
            self._compositor = Compositor(plate)
            print(f"Clean plate tersimpan di {self.cfg.cleanplate_path}")
            return
        print("Kalibrasi gagal: frame tidak pernah kosong. Efek dinonaktifkan.")

    def _grab_frames(self, count: int) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        deadline = time.monotonic() + 10.0
        while len(frames) < count and time.monotonic() < deadline:
            ok, frame = self._capture.read()
            if not ok:
                continue
            frames.append(frame)
        return frames

    def run(self) -> None:
        capture = cv2.VideoCapture(self.cfg.camera_index)
        if not capture.isOpened():
            raise RuntimeError(
                f"Kamera index {self.cfg.camera_index} tidak bisa dibuka. "
                "Cek kabel/permission kamera atau ganti camera.index di config.toml."
            )
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.cfg.camera_width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.cfg.camera_height)
        capture.set(cv2.CAP_PROP_FPS, self.cfg.camera_fps)
        self._capture = capture

        try:
            self.plate = load_cleanplate(self.cfg.cleanplate_path)
            if self.plate is None:
                self.calibrate()
            if self.plate is not None:
                self._compositor = Compositor(self.plate)
            if self.plate is None:
                raise RuntimeError(
                    "Clean plate belum tersedia. Jalankan dengan --calibrate."
                )

            if self.enable_vcam:
                self._vcam = VirtualCam(
                    self.cfg.camera_width, self.cfg.camera_height, self.cfg.camera_fps
                )
            self._detector = SealDetector(
                str(Path(self.model_dir) / HAND_MODEL),
                self.cfg.gesture_confidence_min,
            )
            self._hotkey = GlobalHotkey(self.cfg.hotkey_global)
            self._hotkey.register()

            start = time.monotonic()
            fps_window_start = start
            fps_frames = 0
            fps_display = float(self.cfg.camera_fps)
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                now_ms = int((time.monotonic() - start) * 1000.0)
                seal = self._detector.detect(frame, now_ms)
                out = self.process_frame(frame, now_ms, seal)
                if self._hotkey is not None and self._hotkey.is_triggered():
                    self.state_machine.force_normal(now_ms)
                fps_frames += 1
                now_mono = time.monotonic()
                if now_mono - fps_window_start >= 0.5:
                    fps_display = fps_frames / (now_mono - fps_window_start)
                    fps_frames = 0
                    fps_window_start = now_mono
                preview_source = (
                    frame
                    if self.state_machine.state is JutsuState.HIDDEN
                    else out
                )
                preview = render_preview(
                    preview_source,
                    self.state_machine.state.value,
                    self.state_machine.progress,
                    fps_display,
                    "ESC = batal",
                )
                if self._vcam is not None:
                    self._vcam.send(out)
                    self._vcam.sleep_until_next_frame()
                key = show(preview)
                if key == 27:
                    self.state_machine.force_normal(now_ms)
        finally:
            self.close()

    def close(self) -> None:
        if self._vcam is not None:
            self._vcam.close()
            self._vcam = None
        if self._detector is not None:
            self._detector.close()
            self._detector = None
        if self._hotkey is not None:
            self._hotkey.unregister()
            self._hotkey = None
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        if self.segmenter is not None and not self._injected_segmenter:
            self.segmenter.close()
            self.segmenter = None
        close_window()
