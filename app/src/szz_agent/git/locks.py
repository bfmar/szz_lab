"""Thread-safe keyed lock manager for serializing per-repository mutations."""

from __future__ import annotations

from collections.abc import Hashable, Iterator
from contextlib import contextmanager
import threading
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)


class KeyedLockManager(Generic[K]):
    """Provides a dedicated `threading.Lock` per key (e.g., per bare clone path)."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[K, threading.Lock] = {}

    def get_lock(self, key: K) -> threading.Lock:
        with self._guard:
            lock = self._locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._locks[key] = lock
            return lock

    @contextmanager
    def acquire(self, key: K) -> Iterator[None]:
        lock = self.get_lock(key)
        with lock:
            yield
