"""Unit tests for src.util.cache."""

import logging
import stat
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.globals import get_llm_cache, set_llm_cache
from langchain_core.outputs import Generation
from pytest import MonkeyPatch

import src.util.cache as cache_module
from src.exception import ValidationError
from src.util.cache import SQLiteLLMCache, TTLCache, clear_llm_cache, close_llm_cache, configure_llm_cache


def test_sqlite_llm_cache_round_trip(tmp_path: Path) -> None:
    """SQLiteLLMCache stores, retrieves, clears, restricts mode to 0600, and closes cleanly."""
    database_path = tmp_path / "llm_cache.sqlite"
    cache = SQLiteLLMCache(database_path)
    try:
        assert stat.S_IMODE(database_path.stat().st_mode) == 0o600
        assert cache.lookup("hello", "gemini") is None

        generations = [Generation(text="world")]
        cache.update("hello", "gemini", generations)
        cached = cache.lookup("hello", "gemini")

        assert cached is not None
        assert len(cached) == 1
        assert cached[0].text == "world"

        cache.clear()
        assert cache.lookup("hello", "gemini") is None
    finally:
        cache.close()


def test_sqlite_llm_cache_evicts_corrupted_row(tmp_path: Path) -> None:
    """SQLiteLLMCache returns None and deletes corrupted serialized entries."""
    database_path = tmp_path / "corrupt_cache.sqlite"
    cache = SQLiteLLMCache(database_path)
    try:
        with cache._lock:
            cache._conn.execute(
                "INSERT INTO llm_cache (prompt, llm_string, idx, response) VALUES (?, ?, ?, ?)",
                ("bad", "gemini", 0, "{not-valid-json"),
            )
            cache._conn.commit()

        assert cache.lookup("bad", "gemini") is None
        with cache._lock:
            row_count = cache._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0]
        assert row_count == 0
    finally:
        cache.close()


def test_ttl_cache_lru_eviction_expiry_and_stats() -> None:
    """TTLCache enforces LRU eviction, TTL expiration, and accurate stats."""
    current_time = [100.0]
    with patch("src.util.cache.time.monotonic", side_effect=lambda: current_time[0]):
        cache: TTLCache[int] = TTLCache(max_entries=2, ttl_seconds=10.0, enabled=True)
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.get("a") == 1  # Promote 'a' to MRU

        cache.set("c", 3)  # Evict LRU 'b'
        assert cache.get("b") is None
        assert cache.get("a") == 1

        current_time[0] = 111.0  # Expire 'a' and 'c'
        assert cache.get("a") is None

        stats = cache.stats()
        assert stats["enabled"] is True
        assert stats["max_entries"] == 2
        assert stats["ttl_seconds"] == 10.0
        assert stats["size"] == 0
        assert stats["hits"] == 2
        assert stats["misses"] == 2


def test_configure_and_clear_llm_cache() -> None:
    """configure_llm_cache and clear_llm_cache initialize, clear, and restore global cache."""
    previous_cache = get_llm_cache()
    try:
        configure_llm_cache()
        cache = get_llm_cache()
        assert cache is not None
        clear_llm_cache()
        assert get_llm_cache() is cache
    finally:
        set_llm_cache(previous_cache)


def test_configure_llm_cache_sqlite_validation_and_close(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """configure_llm_cache validates sqlite path/backend/maxsize and closes replaced SQLite connections."""
    previous_cache = get_llm_cache()
    monkeypatch.setattr(cache_module, "ROOT", tmp_path)
    try:
        sqlite_cache = configure_llm_cache(
            params={
                "caching": {
                    "enabled": True,
                    "llm_cache_enabled": True,
                    "llm_cache_backend": "sqlite",
                    "llm_cache_sqlite_path": "files/cache/llm_cache.db",
                }
            }
        )
        assert isinstance(sqlite_cache, SQLiteLLMCache)
        assert get_llm_cache() is sqlite_cache

        with pytest.raises(ValidationError, match="must resolve within"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "sqlite",
                        "llm_cache_sqlite_path": "../escape.db",
                    }
                }
            )

        with pytest.raises(ValidationError, match="must resolve within"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "sqlite",
                        "llm_cache_sqlite_path": "config/params.yml",
                    }
                }
            )

        with pytest.raises(ValidationError, match="suffix"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "sqlite",
                        "llm_cache_sqlite_path": "files/cache/notes.txt",
                    }
                }
            )

        with pytest.raises(ValidationError, match="Unsupported llm_cache_backend"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "sqllite",
                    }
                }
            )

        with pytest.raises(ValidationError, match="positive"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "memory",
                        "llm_cache_maxsize": 0,
                    }
                }
            )

        with pytest.raises(ValidationError, match="positive integer"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "memory",
                        "llm_cache_maxsize": True,
                    }
                }
            )

        with pytest.raises(ValidationError, match="positive integer"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "memory",
                        "llm_cache_maxsize": 1.5,
                    }
                }
            )

        with pytest.raises(ValidationError, match="Invalid llm_cache_sqlite_path"):
            configure_llm_cache(
                params={
                    "caching": {
                        "enabled": True,
                        "llm_cache_enabled": True,
                        "llm_cache_backend": "sqlite",
                        "llm_cache_sqlite_path": None,
                    }
                }
            )

        with pytest.raises(ValidationError, match="mapping"):
            configure_llm_cache(params={"caching": ["bad"]})

        assert close_llm_cache() is True
        assert get_llm_cache() is None
        assert close_llm_cache() is False
        assert configure_llm_cache(params={"caching": {"enabled": False}}) is None
    finally:
        close_llm_cache()
        set_llm_cache(previous_cache)


def test_ttl_cache_rejects_bool_and_non_finite_args() -> None:
    """TTLCache rejects booleans, floats for max_entries, negatives, and NaN/inf TTLs."""
    for bad_max_entries in (True, False, 1.5, -1):
        with pytest.raises(ValueError, match="max_entries"):
            TTLCache(max_entries=bad_max_entries)  # type: ignore[arg-type]
    for bad_ttl in (True, False, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ttl_seconds"):
            TTLCache(ttl_seconds=bad_ttl)


def test_sqlite_llm_cache_rejects_symlink_and_redacts_corrupt_log(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """SQLiteLLMCache rejects symlink targets via O_NOFOLLOW and omits raw error text on corrupt rows."""
    target_path = tmp_path / "real.sqlite"
    target_path.write_bytes(b"")
    symlink_path = tmp_path / "link.sqlite"
    symlink_path.symlink_to(target_path)
    with pytest.raises(OSError):
        SQLiteLLMCache(symlink_path)

    database_path = tmp_path / "corrupt.sqlite"
    cache = SQLiteLLMCache(database_path)
    try:
        with cache._lock:
            cache._conn.execute(
                "INSERT INTO llm_cache (prompt, llm_string, idx, response) VALUES (?, ?, ?, ?)",
                ("secret", "gemini", 0, "{secret-corrupt-token"),
            )
            cache._conn.commit()
        with caplog.at_level(logging.WARNING):
            assert cache.lookup("secret", "gemini") is None
        assert "error_type=" in caplog.text
        assert "secret-corrupt-token" not in caplog.text
    finally:
        cache.close()
