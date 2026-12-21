from __future__ import annotations

from enum import Enum


class JutsuState(Enum):
    NORMAL = "NORMAL"
    CHARGING = "CHARGING"
    VANISHING = "VANISHING"
    HIDDEN = "HIDDEN"
    APPEARING = "APPEARING"


class StateMachine:
    def __init__(
        self,
        hold_ms: int,
        charge_ms: int,
        release_grace_ms: int,
        vanish_ms: int,
        appear_ms: int,
    ) -> None:
        self.hold_ms = int(hold_ms)
        self.charge_ms = int(charge_ms)
        self.release_grace_ms = int(release_grace_ms)
        self.vanish_ms = int(vanish_ms)
        self.appear_ms = int(appear_ms)
        self.state = JutsuState.NORMAL
        self.progress = 0.0
        self._state_since_ms = 0
        self._seal_since_ms: int | None = None
        self._last_seal_ms = 0
        self._armed = True

    def update(self, now_ms: int, seal: bool) -> JutsuState:
        if seal:
            if self._seal_since_ms is None:
                self._seal_since_ms = now_ms
            self._last_seal_ms = now_ms
        else:
            self._seal_since_ms = None
            self._armed = True

        if self.state is JutsuState.NORMAL:
            self._update_normal(now_ms, seal)
        elif self.state is JutsuState.CHARGING:
            self._update_charging(now_ms, seal)
        elif self.state is JutsuState.VANISHING:
            self._update_vanishing(now_ms, seal)
        elif self.state is JutsuState.HIDDEN:
            self._update_hidden(now_ms, seal)
        else:
            self._update_appearing(now_ms, seal)

        self._refresh_progress(now_ms)
        return self.state

    def force_normal(self, now_ms: int) -> None:
        seal_held = self._seal_since_ms is not None
        self._enter(JutsuState.NORMAL, now_ms)
        self._seal_since_ms = None
        self._armed = not seal_held

    def cancel_scene(self, now_ms: int) -> None:
        if self.state in (JutsuState.HIDDEN, JutsuState.VANISHING):
            self.force_normal(now_ms)

    def _enter(self, state: JutsuState, now_ms: int) -> None:
        self.state = state
        self._state_since_ms = now_ms
        self.progress = 0.0

    def _held_ms(self, now_ms: int) -> int:
        if self._seal_since_ms is None:
            return 0
        return now_ms - self._seal_since_ms

    def _update_normal(self, now_ms: int, seal: bool) -> None:
        if not seal or not self._armed:
            return
        if self._held_ms(now_ms) >= self.hold_ms:
            self._enter(JutsuState.CHARGING, now_ms)

    def _update_charging(self, now_ms: int, seal: bool) -> None:
        if not seal and now_ms - self._last_seal_ms > self.release_grace_ms:
            self._enter(JutsuState.NORMAL, now_ms)
            return
        if now_ms - self._state_since_ms >= self.charge_ms:
            self._enter(JutsuState.VANISHING, now_ms)

    def _update_vanishing(self, now_ms: int, seal: bool) -> None:
        if now_ms - self._state_since_ms >= self.vanish_ms:
            self._enter(JutsuState.HIDDEN, now_ms)
            self._armed = not seal

    def _update_hidden(self, now_ms: int, seal: bool) -> None:
        if not seal or not self._armed:
            return
        if self._held_ms(now_ms) >= self.hold_ms:
            self._enter(JutsuState.APPEARING, now_ms)

    def _update_appearing(self, now_ms: int, seal: bool) -> None:
        if now_ms - self._state_since_ms >= self.appear_ms:
            self._enter(JutsuState.NORMAL, now_ms)
            self._armed = not seal

    def _refresh_progress(self, now_ms: int) -> None:
        elapsed = now_ms - self._state_since_ms
        if self.state is JutsuState.CHARGING:
            self.progress = self._clamp(elapsed, self.charge_ms)
        elif self.state is JutsuState.VANISHING:
            self.progress = self._clamp(elapsed, self.vanish_ms)
        elif self.state is JutsuState.APPEARING:
            self.progress = self._clamp(elapsed, self.appear_ms)
        else:
            self.progress = 0.0

    @staticmethod
    def _clamp(elapsed: int, duration: int) -> float:
        if duration <= 0:
            return 1.0
        value = elapsed / duration
        if value < 0.0:
            return 0.0
        if value > 1.0:
            return 1.0
        return value
