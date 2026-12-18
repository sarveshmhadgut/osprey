"""
cache.py: Thread-safe TTL/LRU caching primitives and LangChain LLM cache configuration.
"""

import math
import os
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

from src.config import ROOT, get_params
from src.exception import MyException, ValidationError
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
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 0:
            raise ValueError("max_entries must be a non-negative integer")
        if (
            isinstance(ttl_seconds, bool)
            or not isinstance(ttl_seconds, (int, float))
            or not math.isfinite(float(ttl_seconds))
            or float(ttl_seconds) < 0
        ):
            raise ValueError("ttl_seconds must be a finite non-negative number")

        self.max_entries: int = max_entries
        self.ttl_seconds: float = float(ttl_seconds)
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
        open_flags: int = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
        file_descriptor: int = os.open(self.database_path, open_flags, 0o600)
        try:
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(file_descriptor, 0o600)
                else:
                    os.chmod(self.database_path, 0o600)
            except OSError as chmod_error:
                logging.warning(f"Could not restrict SQLite LLM cache permissions (error_type={type(chmod_error).__name__}).")
        finally:
            os.close(file_descriptor)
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

        try:
            generations: list[Generation] = [loads(serialized_item, allowed_objects="core") for (serialized_item,) in rows]
            return generations
        except (ValueError, TypeError, KeyError) as load_error:
            logging.warning(f"Evicting corrupted SQLite LLM cache entry (error_type={type(load_error).__name__}).")
            with self._lock:
                self._conn.execute(
                    "DELETE FROM llm_cache WHERE prompt = ? AND llm_string = ?",
                    (prompt, llm_string),
                )
                self._conn.commit()
            return None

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

    def close(self) -> None:
        """Close the underlying SQLite database connection."""
        with self._lock:
            self._conn.close()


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
        raw_caching: Any = resolved_params.get("caching")
        if raw_caching is None:
            caching_config: dict[str, Any] = {}
        elif isinstance(raw_caching, dict):
            caching_config = raw_caching
        else:
            raise ValidationError("Configured 'caching' section must be a mapping.", sys)
        enabled: bool = bool(caching_config.get("enabled", True))
        llm_enabled: bool = bool(caching_config.get("llm_cache_enabled", True))

        if not (enabled and llm_enabled):
            close_llm_cache()
            set_llm_cache(None)
            logging.info("LangChain LLM cache disabled via configuration.")
            return None

        backend: str = str(caching_config.get("llm_cache_backend", "memory")).strip().lower()
        cache_instance: BaseCache
        if backend == "sqlite":
            raw_sqlite_path: Any = (
                caching_config["llm_cache_sqlite_path"] if "llm_cache_sqlite_path" in caching_config else "files/cache/llm_cache.db"
            )
            if not isinstance(raw_sqlite_path, str):
                raise ValidationError("Invalid llm_cache_sqlite_path.", sys)
            raw_path: str = raw_sqlite_path.strip()
            if not raw_path or "\x00" in raw_path:
                raise ValidationError("Invalid llm_cache_sqlite_path.", sys)
            sqlite_path: Path = Path(raw_path)
            root_dirpath: Path = ROOT.resolve()
            files_dirpath: Path = (root_dirpath / "files").resolve()
            resolved_sqlite_path: Path = (sqlite_path if sqlite_path.is_absolute() else root_dirpath / sqlite_path).resolve()
            if resolved_sqlite_path == files_dirpath or not resolved_sqlite_path.is_relative_to(files_dirpath):
                raise ValidationError(f"SQLite LLM cache path must resolve within {files_dirpath}: {raw_path}", sys)
            if resolved_sqlite_path.suffix.lower() not in {".db", ".sqlite", ".sqlite3"}:
                raise ValidationError(
                    f"SQLite LLM cache path must use a .db, .sqlite, or .sqlite3 suffix: {raw_path}",
                    sys,
                )
            cache_instance = SQLiteLLMCache(database_path=resolved_sqlite_path)
            logging.info(f"Configured SQLite LLM cache at {resolved_sqlite_path}.")
        elif backend == "memory":
            maxsize_raw: Any = caching_config["llm_cache_maxsize"] if "llm_cache_maxsize" in caching_config else 512
            if maxsize_raw is not None and (isinstance(maxsize_raw, bool) or not isinstance(maxsize_raw, int) or maxsize_raw <= 0):
                raise ValidationError(f"llm_cache_maxsize must be a positive integer, got {maxsize_raw!r}.", sys)
            maxsize: int | None = maxsize_raw
            cache_instance = InMemoryCache(maxsize=maxsize)
            logging.info(f"Configured InMemoryCache for LLM calls (maxsize={maxsize}).")
        else:
            raise ValidationError(
                f"Unsupported llm_cache_backend: {backend!r} (expected 'memory' or 'sqlite').",
                sys,
            )

        previous_cache: BaseCache | None = get_llm_cache()
        if isinstance(previous_cache, SQLiteLLMCache) and previous_cache is not cache_instance:
            previous_cache.close()

        set_llm_cache(cache_instance)
        return cache_instance

    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to configure LLM cache (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def close_llm_cache() -> bool:
    """Close and unset the active global SQLite LLM cache if configured."""
    active_cache: BaseCache | None = get_llm_cache()
    if not isinstance(active_cache, SQLiteLLMCache):
        return False
    active_cache.close()
    set_llm_cache(None)
    logging.info("Closed global SQLite LLM cache.")
    return True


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
    "close_llm_cache",
    "configure_llm_cache",
]
