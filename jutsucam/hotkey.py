from __future__ import annotations

import ctypes
import ctypes.wintypes
import sys
import threading

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008

MOD_MAP = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "shift": MOD_SHIFT,
    "alt": MOD_ALT,
    "win": MOD_WIN,
    "super": MOD_WIN,
}

SPECIAL_VK = {
    "space": 0x20,
    "esc": 0x1B,
    "escape": 0x1B,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "backspace": 0x08,
}

HOTKEY_ID = 0x4A43


def parse_hotkey(hotkey: str) -> tuple[int, int] | None:
    if not isinstance(hotkey, str):
        return None
    parts = [p.strip().lower() for p in hotkey.split("+")]
    if not parts or any(not p for p in parts):
        return None
    modifiers = 0
    key: str | None = None
    for part in parts:
        if part in MOD_MAP:
            modifiers |= MOD_MAP[part]
        elif key is None:
            key = part
        else:
            return None
    if key is None or modifiers == 0:
        return None
    vk = _key_to_vk(key)
    if vk is None:
        return None
    return modifiers, vk


def _key_to_vk(key: str) -> int | None:
    if key in SPECIAL_VK:
        return SPECIAL_VK[key]
    if len(key) == 1 and key.isalnum():
        return ord(key.upper())
    if key.startswith("f") and key[1:].isdigit():
        number = int(key[1:])
        if 1 <= number <= 24:
            return 0x70 + number - 1
    return None


class GlobalHotkey:
    def __init__(self, hotkey: str) -> None:
        self.hotkey = hotkey
        self._parsed = parse_hotkey(hotkey)
        self._triggered = threading.Event()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._registered = False

    def register(self) -> bool:
        if sys.platform != "win32":
            return False
        if self._parsed is None:
            return False
        if self._registered:
            return True
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        self._registered = True
        return True

    def _run(self) -> None:
        user32 = ctypes.windll.user32
        modifiers, vk = self._parsed
        ok = user32.RegisterHotKey(None, HOTKEY_ID, modifiers, vk)
        if not ok:
            self._registered = False
            return
        try:
            msg = ctypes.wintypes.MSG()
            while not self._stop.is_set():
                result = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if result == 0 or result == -1:
                    break
                if msg.message == 0x0312 and msg.wParam == HOTKEY_ID:
                    self._triggered.set()
        finally:
            user32.UnregisterHotKey(None, HOTKEY_ID)

    def is_triggered(self) -> bool:
        if self._triggered.is_set():
            self._triggered.clear()
            return True
        return False

    def unregister(self) -> None:
        self._stop.set()
        self._registered = False
        if sys.platform == "win32":
            try:
                ctypes.windll.user32.PostThreadMessageW(
                    self._thread.ident if self._thread else 0, 0x0012, 0, 0
                )
            except Exception:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._thread = None
