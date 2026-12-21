from __future__ import annotations

import cv2
import numpy as np

WINDOW_NAME = "JutsuCam"
BAR_WIDTH = 120
BAR_HEIGHT = 10
MARGIN = 12
FONT = cv2.FONT_HERSHEY_SIMPLEX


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


def show(frame: np.ndarray) -> int:
    cv2.imshow(WINDOW_NAME, frame)
    return cv2.waitKey(1) & 0xFF


def close_window() -> None:
    cv2.destroyAllWindows()
