"""Orthogonal component registries for hybridization and ablation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class PuzzleRegistry(Generic[T]):
    """Typed registry of swappable causal world-model puzzles."""

    def __init__(self, category: str) -> None:
        self._category = category
        self._items: dict[str, T] = {}

    @property
    def category(self) -> str:
        return self._category

    def register(self, name: str) -> Callable[[T], T]:
        """Decorator registering a puzzle class or callable under `name`."""

        def _decorator(obj: T) -> T:
            if name in self._items:
                raise KeyError(f"Duplicate {self._category} puzzle: {name!r}")
            self._items[name] = obj
            return obj

        return _decorator

    def get(self, name: str) -> T:
        if name not in self._items:
            available = ", ".join(sorted(self._items))
            raise KeyError(f"Unknown {self._category} puzzle {name!r}; available: [{available}]")
        return self._items[name]

    def create(self, name: str, *args: Any, **kwargs: Any) -> Any:
        factory = self.get(name)
        if not callable(factory):
            raise TypeError(f"Registered {self._category} puzzle {name!r} is not callable")
        return factory(*args, **kwargs)

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._items))

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)


WORLDS: PuzzleRegistry[Any] = PuzzleRegistry("worlds")
INDUCERS: PuzzleRegistry[Any] = PuzzleRegistry("inducers")
PRUNERS: PuzzleRegistry[Any] = PuzzleRegistry("pruners")
PLANNERS: PuzzleRegistry[Any] = PuzzleRegistry("planners")
GOVERNORS: PuzzleRegistry[Any] = PuzzleRegistry("governors")
