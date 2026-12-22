import time

import numpy as np

from jutsucam.camera import ThreadedCapture
from jutsucam.compositor import Compositor
from jutsucam.effects.crows import CrowSystem
from jutsucam.gestures import AsyncSealDetector


class _Capture:
    def read(self):
        time.sleep(0.01)
        return True, np.zeros((4, 4, 3), np.uint8)

    def release(self):
        pass


class _SlowDetector:
    last_hands: list = []

    def detect(self, frame, timestamp_ms):
        time.sleep(0.1)
        return True

    def close(self):
        pass


def test_threaded_capture_delivers_frames():
    capture = ThreadedCapture(_Capture())
    ok, frame = capture.read()
    capture.release()
    assert ok
    assert frame.shape == (4, 4, 3)


def test_async_detector_does_not_block():
    detector = AsyncSealDetector(_SlowDetector())
    frame = np.zeros((72, 128, 3), np.uint8)
    started = time.monotonic()
    detector.detect(frame, 0)
    assert time.monotonic() - started < 0.05
    time.sleep(0.3)
    assert detector.detect(frame, 300) is True
    detector.close()


def test_appear_ends_on_the_live_frame():
    live = np.full((20, 20, 3), 200, np.uint8)
    compositor = Compositor(np.full((20, 20, 3), 50, np.uint8))
    assert np.array_equal(compositor.reveal(live, 1.0), live)
    assert np.array_equal(compositor.reveal(live, 0.0), compositor.clean(live))


def test_gathering_crows_are_gone_when_appear_ends():
    crows = CrowSystem(
        count=20, size_min=20, size_max=40, width=400, height=400, seed=2
    )
    mask = np.zeros((400, 400), np.uint8)
    mask[180:220, 180:220] = 255
    crows.spawn_to_mask(mask, duration_s=2.8)
    for _ in range(90):
        crows.update(33)
    assert crows.particle_count == 0