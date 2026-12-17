"""
cache.py: Thread-safe TTL/LRU caching primitives and LangChain LLM cache configuration.
"""

import sqlite3
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Hashable
from pathlib import Path
from typing import Any

from langchain_core.caches import RETURN_VAL_TYPE, BaseCache, InMemoryCache
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.load import dumps, loads
from langchain_core.outputs import Generation

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_params
from src.exception import MyException
from src.logger import logging


class TTLCache[V]:
    """Thread-safe bounded LRU cache with per-entry time-to-live expiration."""

    def __init__(
        self,
        max_entries: int = 128,
        ttl_seconds: float = 600.0,
        enabled: bool = True,
    ) -> None:
        """Initialize the TTL cache."""
        if max_entries < 0:
            raise ValueError("max_entries must be non-negative")
        if ttl_seconds < 0:
            raise ValueError("ttl_seconds must be non-negative")

        self.max_entries: int = max_entries
        self.ttl_seconds: float = ttl_seconds
        self.enabled: bool = enabled
        self._entries: OrderedDict[Hashable, tuple[float, V]] = OrderedDict()
        self._lock: threading.RLock = threading.RLock()
        self._hits: int = 0
        self._misses: int = 0

    def _purge_expired_locked(self, now: float) -> None:
        """Remove all expired entries while holding the internal lock."""
        if self.ttl_seconds <= 0:
            self._entries.clear()
            return
        expired_keys: list[Hashable] = [key for key, (expires_at, _) in self._entries.items() if now >= expires_at]
        for key in expired_keys:
            self._entries.pop(key, None)

    def get(self, key: Hashable) -> V | None:
        """Return the cached value for `key` if present and unexpired, else None."""
        if not self.enabled or self.max_entries == 0 or self.ttl_seconds == 0:
            return None

        with self._lock:
            now: float = time.monotonic()
            entry: tuple[float, V] | None = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None

            expires_at, value = entry
            if now >= expires_at:
                self._entries.pop(key, None)
                self._misses += 1
                return None

            self._entries.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: Hashable, value: V) -> None:
        """Insert or update a cached entry, evicting LRU items when full.

        Args:
            key (Hashable): Cache key.
            value (V): Value to cache.
        """
        if not self.enabled or self.max_entries == 0 or self.ttl_seconds == 0:
            return

        with self._lock:
            now: float = time.monotonic()
            self._purge_expired_locked(now)

            if key in self._entries:
                self._entries.move_to_end(key)
            elif len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)

            self._entries[key] = (now + self.ttl_seconds, value)

    def clear(self) -> int:
        """Remove all entries from the cache and return the number evicted."""
        with self._lock:
            count: int = len(self._entries)
            self._entries.clear()
            return count

    def stats(self) -> dict[str, Any]:
        """Return cache telemetry including size, hit/miss counts, and configuration."""
        with self._lock:
            self._purge_expired_locked(time.monotonic())
            return {
                "enabled": self.enabled,
                "size": len(self._entries),
                "max_entries": self.max_entries,
                "ttl_seconds": self.ttl_seconds,
                "hits": self._hits,
                "misses": self._misses,
            }


class SQLiteLLMCache(BaseCache):
    """Lightweight SQLite-backed LangChain LLM cache using core serialization."""

    def __init__(self, database_path: Path | str) -> None:
        """Initialize the SQLite LLM cache and ensure schema exists.

        Args:
            database_path (Path | str): Path to the SQLite database file.
        """
        self.database_path: Path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock: threading.RLock = threading.RLock()
        self._conn: sqlite3.Connection = sqlite3.connect(
            str(self.database_path),
            check_same_thread=False,
        )
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    prompt TEXT NOT NULL,
                    llm_string TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    response TEXT NOT NULL,
                    PRIMARY KEY (prompt, llm_string, idx)
                )
                """
            )
            self._conn.commit()

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        """Look up cached LLM generations for `(prompt, llm_string)`."""
        with self._lock:
            cursor: sqlite3.Cursor = self._conn.execute(
                "SELECT response FROM llm_cache WHERE prompt = ? AND llm_string = ? ORDER BY idx ASC",
                (prompt, llm_string),
            )
            rows: list[tuple[str]] = cursor.fetchall()

        if not rows:
            return None

        generations: list[Generation] = [loads(serialized_item, allowed_objects="core") for (serialized_item,) in rows]
        return generations

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        """Persist serialized LLM generations for `(prompt, llm_string)`."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM llm_cache WHERE prompt = ? AND llm_string = ?",
                (prompt, llm_string),
            )
            items: list[tuple[str, str, int, str]] = [
                (prompt, llm_string, generation_index, dumps(generation)) for generation_index, generation in enumerate(return_val)
            ]
            if items:
                self._conn.executemany(
                    "INSERT INTO llm_cache (prompt, llm_string, idx, response) VALUES (?, ?, ?, ?)",
                    items,
                )
            self._conn.commit()

    def clear(self, **kwargs: Any) -> None:
        """Delete all cached LLM entries from SQLite storage."""
        with self._lock:
            self._conn.execute("DELETE FROM llm_cache")
            self._conn.commit()


def configure_llm_cache(params: dict[str, Any] | None = None) -> BaseCache | None:
    """Configure global LangChain LLM cache from repository parameters.

    Args:
        params (dict[str, Any] | None): Optional pre-loaded params dictionary.

    Returns:
        BaseCache | None: Configured cache instance, or None if disabled.

    Raises:
        MyException: If cache initialization fails.
    """
    try:
        resolved_params: dict[str, Any] = params if params is not None else get_params()
        caching_config: dict[str, Any] = resolved_params.get("caching") or {}
        enabled: bool = bool(caching_config.get("enabled", True))
        llm_enabled: bool = bool(caching_config.get("llm_cache_enabled", True))

        if not (enabled and llm_enabled):
            set_llm_cache(None)
            logging.info("LangChain LLM cache disabled via configuration.")
            return None

        backend: str = str(caching_config.get("llm_cache_backend", "memory")).strip().lower()
        cache_instance: BaseCache
        if backend == "sqlite":
            raw_path: str = str(caching_config.get("llm_cache_sqlite_path", "files/cache/llm_cache.db"))
            sqlite_path: Path = Path(raw_path)
            if not sqlite_path.is_absolute():
                sqlite_path = (ROOT / sqlite_path).resolve()
            cache_instance = SQLiteLLMCache(database_path=sqlite_path)
            logging.info(f"Configured SQLite LLM cache at {sqlite_path}.")
        else:
            maxsize_raw: Any = caching_config.get("llm_cache_maxsize", 512)
            maxsize: int | None = int(maxsize_raw) if maxsize_raw is not None else None
            cache_instance = InMemoryCache(maxsize=maxsize)
            logging.info(f"Configured InMemoryCache for LLM calls (maxsize={maxsize}).")

        set_llm_cache(cache_instance)
        return cache_instance

    except Exception as e:
        logging.info(f"Failed to configure LLM cache: {e}")
        raise MyException(e, sys) from e


def clear_llm_cache() -> bool:
    """Clear the active global LangChain LLM cache if configured.

    Returns:
        bool: True if a cache was active and cleared, False otherwise.
    """
    active_cache: BaseCache | None = get_llm_cache()
    if active_cache is None:
        return False
    active_cache.clear()
    logging.info("Cleared global LangChain LLM cache.")
    return True


__all__: list[str] = [
    "SQLiteLLMCache",
    "TTLCache",
    "clear_llm_cache",
    "configure_llm_cache",
]
