from pathlib import Path

from langchain_core.outputs import Generation

from src.util.cache import SQLiteLLMCache


def test_sqlite_llm_cache_round_trip(tmp_path: Path) -> None:
    database_path = tmp_path / "llm_cache.sqlite"
    cache = SQLiteLLMCache(database_path)

    assert cache.lookup("hello", "gemini") is None

    generations = [Generation(text="world")]
    cache.update("hello", "gemini", generations)
    cached = cache.lookup("hello", "gemini")

    assert cached is not None
    assert len(cached) == 1
    assert cached[0].text == "world"

    cache.clear()
    assert cache.lookup("hello", "gemini") is None
