"""Thread-safe bounded TTL LRU caches for embeddings, retrieval, and web search."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from typing import Any

from backend.app.core.config import get_settings


class TTLCache:
    """Simple bounded LRU cache with per-entry expiration timestamps."""

    def __init__(self, max_entries: int = 512, ttl_seconds: int = 300) -> None:
        self.max_entries = max(1, max_entries)
        self.ttl_seconds = max(1, ttl_seconds)
        self._lock = threading.Lock()
        self._data: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, value = entry
            if expires_at <= now:
                del self._data[key]
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        ttl = self.ttl_seconds if ttl_seconds is None else max(1, ttl_seconds)
        expires_at = time.monotonic() + ttl
        with self._lock:
            self._data[key] = (expires_at, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
            self.hits = 0
            self.misses = 0

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "size": len(self._data),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self.hits,
                "misses": self.misses,
            }


def make_cache_key(*parts: Any) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class CacheRegistry:
    """Shared application caches scoped strictly to non-private/shared resources."""

    def __init__(self) -> None:
        s = get_settings()
        self.embeddings = TTLCache(max_entries=s.cache_max_entries, ttl_seconds=max(s.cache_ttl_seconds, 1800))
        self.rag = TTLCache(max_entries=s.cache_max_entries, ttl_seconds=s.cache_ttl_seconds)
        self.web_search = TTLCache(max_entries=min(s.cache_max_entries, 256), ttl_seconds=s.cache_ttl_seconds)
        self.direct_responses = TTLCache(max_entries=min(s.cache_max_entries, 256), ttl_seconds=s.cache_ttl_seconds)

    def stats(self) -> dict[str, dict[str, int]]:
        return {
            "embeddings": self.embeddings.stats(),
            "rag": self.rag.stats(),
            "web_search": self.web_search.stats(),
            "direct_responses": self.direct_responses.stats(),
        }

    def clear_all(self) -> None:
        self.embeddings.clear()
        self.rag.clear()
        self.web_search.clear()
        self.direct_responses.clear()


caches = CacheRegistry()
