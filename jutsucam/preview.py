from __future__ import annotations

import cv2
import numpy as np

WINDOW_NAME = "JutsuCam"
CALIBRATION_WINDOW_NAME = "JutsuCam Kalibrasi"
BAR_WIDTH = 120
BAR_HEIGHT = 10
MARGIN = 12
FONT = cv2.FONT_HERSHEY_SIMPLEX
HAND_BONES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 4),
    (0, 5),
    (5, 6),
    (6, 7),
    (7, 8),
    (5, 9),
    (9, 10),
    (10, 11),
    (11, 12),
    (9, 13),
    (13, 14),
    (14, 15),
    (15, 16),
    (13, 17),
    (17, 18),
    (18, 19),
    (19, 20),
    (0, 17),
)


def render_preview(
    frame_bgr: np.ndarray,
    state_name: str,
    progress: float,
    fps: float,
    hint: str = "",
) -> np.ndarray:
    out = frame_bgr.copy()
    height = out.shape[0]
    cv2.putText(
        out,
        f"{state_name}",
        (MARGIN, MARGIN + 18),
        FONT,
        0.55,
        (0, 255, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"{fps:.0f} fps",
        (MARGIN, MARGIN + 38),
        FONT,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    if state_name == "CHARGING":
        value = float(np.clip(progress, 0.0, 1.0))
        x0 = MARGIN
        y0 = height - MARGIN - BAR_HEIGHT
        cv2.rectangle(
            out,
            (x0, y0),
            (x0 + BAR_WIDTH, y0 + BAR_HEIGHT),
            (60, 60, 60),
            -1,
        )
        filled = int(BAR_WIDTH * value)
        if filled > 0:
            cv2.rectangle(
                out,
                (x0, y0),
                (x0 + filled, y0 + BAR_HEIGHT),
                (0, 0, 255),
                -1,
            )
    if hint:
        cv2.putText(
            out,
            hint,
            (MARGIN, height - MARGIN - BAR_HEIGHT - 8),
            FONT,
            0.42,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
    return out


def render_calibration_view(
    frame_bgr: np.ndarray, fraction: float, status: str
) -> np.ndarray:
    out = frame_bgr.copy()
    height = out.shape[0]
    color = (0, 255, 0) if status == "MEREKAM" else (0, 255, 255)
    if status == "SELESAI":
        color = (0, 255, 0)
    cv2.putText(
        out,
        f"KALIBRASI: {status}",
        (MARGIN, MARGIN + 18),
        FONT,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        out,
        f"orang: {fraction * 100:.1f}%",
        (MARGIN, MARGIN + 40),
        FONT,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    hint = "keluar dari frame" if status == "MENUNGGU" else "tahan posisi"
    cv2.putText(
        out,
        hint,
        (MARGIN, height - MARGIN),
        FONT,
        0.45,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return out


def render_landmark_debug(
    frame_bgr: np.ndarray,
    hands: list[list[tuple[float, float, float]]],
    seal: bool,
) -> np.ndarray:
    out = frame_bgr.copy()
    height, width = out.shape[0], out.shape[1]
    for hand in hands:
        points = [
            (int(round(p[0] * width)), int(round(p[1] * height))) for p in hand
        ]
        for a, b in HAND_BONES:
            if a < len(points) and b < len(points):
                cv2.line(out, points[a], points[b], (0, 255, 0), 1, cv2.LINE_AA)
        for x, y in points:
            cv2.circle(out, (x, y), 2, (0, 255, 255), -1, cv2.LINE_AA)
    label = f"tangan: {len(hands)}  seal: {'YA' if seal else 'TIDAK'}"
    cv2.putText(
        out,
        label,
        (MARGIN, height - MARGIN),
        FONT,
        0.45,
        (0, 255, 0) if seal else (0, 200, 255),
        1,
        cv2.LINE_AA,
    )
    return out


def show_calibration(frame: np.ndarray) -> int:
    cv2.imshow(CALIBRATION_WINDOW_NAME, frame)
    return cv2.waitKey(1) & 0xFF


def close_calibration() -> None:
    try:
        cv2.destroyWindow(CALIBRATION_WINDOW_NAME)
    except cv2.error:
        pass


def show(frame: np.ndarray) -> int:
    cv2.imshow(WINDOW_NAME, frame)
    return cv2.waitKey(1) & 0xFF


def close_window() -> None:
    cv2.destroyAllWindows()
