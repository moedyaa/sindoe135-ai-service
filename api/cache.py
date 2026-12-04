"""Cache memori sederhana dengan masa berlaku, supaya kuota API generatif tidak cepat habis.

Cache ini hilang saat server restart atau ada banyak worker. Untuk hasil mingguan yang
benar-benar tahan lama, simpan juga ringkasannya di database backend.
"""

import threading
import time
from collections import OrderedDict
from typing import Callable


class TTLCache:
    def __init__(
        self,
        max_items: int = 256,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._max_items = max_items
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> str | None:
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if self._clock() >= expires_at:
                del self._data[key]
                return None
            return value

    def set(self, key: str, value: str, ttl: float) -> None:
        if ttl <= 0:
            return
        with self._lock:
            self._data[key] = (self._clock() + ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self._max_items:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)
