from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Effect(Protocol):
    active: bool

    def update(self, now_ms: int) -> None: ...

    def render(self, frame_bgr: np.ndarray) -> np.ndarray: ...


@runtime_checkable
class Jutsu(Protocol):
    name: str
    gesture: str
    effect: Effect


class JutsuRegistry:
    def __init__(self) -> None:
        self._jutsus: dict[str, Jutsu] = {}

    def register(self, jutsu: Jutsu) -> None:
        self._jutsus[str(jutsu.name)] = jutsu

    def get(self, name: str) -> Jutsu | None:
        return self._jutsus.get(str(name))

    def all(self) -> list[Jutsu]:
        return list(self._jutsus.values())
