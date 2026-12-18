"""Unit tests for src.core.tools."""

import logging
from unittest.mock import MagicMock, patch

import pytest

from src.core.tools import (
    MAX_WEB_SEARCH_RESPONSE_CHARS,
    MAX_WEB_SEARCH_RESULTS,
    MAX_WEB_SEARCH_TIMEOUT_SECONDS,
    _get_web_search_cache,
    _query_ddgs,
    clear_web_search_cache,
    simplify_search_query,
    web_search,
)
from src.exception import ConfigurationError


def test_simplify_search_query_normalizes_whitespace() -> None:
    """simplify_search_query strips punctuation and collapses whitespace."""
    assert simplify_search_query("  What, is osprey?! ") == "What is osprey"


def test_simplify_search_query_strips_punctuation() -> None:
    """simplify_search_query removes punctuation and normalizes whitespace."""
    simplified = simplify_search_query("What is LangGraph's Self-RAG?! ")
    assert "?" not in simplified
    assert "!" not in simplified
    assert "LangGraph" in simplified


def test_web_search_success_no_results_and_network_error() -> None:
    """web_search handles success, empty results, and transient network errors."""
    clear_web_search_cache()
    with patch("src.core.tools._query_ddgs", return_value="LangGraph is a framework."):
        success = web_search.invoke({"search_query": "LangGraph"})
    assert success["status"] == "success"
    assert success["response"] == "LangGraph is a framework."

    clear_web_search_cache()
    with patch("src.core.tools._query_ddgs", return_value=""):
        empty = web_search.invoke({"search_query": "unknown xyz query"})
    assert empty["status"] == "no_results"
    assert empty["response"] == ""

    clear_web_search_cache()
    with patch("src.core.tools._query_ddgs", side_effect=TimeoutError("request timeout")):
        network_err = web_search.invoke({"search_query": "timeout query"})
    assert network_err["status"] == "network_error"
    assert network_err["response"] == ""
    assert "error" not in network_err


def test_web_search_network_error_not_masked_by_no_results_phrase() -> None:
    """A no-results phrase on an earlier backend must not mask a later transient network error."""
    clear_web_search_cache()
    with patch(
        "src.core.tools._query_ddgs",
        side_effect=["No results found", TimeoutError("request timeout")],
    ):
        outcome = web_search.invoke({"search_query": "flaky query"})
    assert outcome["status"] == "network_error"
    assert outcome["response"] == ""
    assert "error" not in outcome


def test_query_ddgs_forwards_timeout_to_init_and_bounds_response() -> None:
    """_query_ddgs configures timeout on DDGS(...) and caps response length."""
    mock_instance = MagicMock()
    mock_instance.text.return_value = [{"body": "x" * (MAX_WEB_SEARCH_RESPONSE_CHARS + 500)}]
    mock_context = MagicMock()
    mock_context.__enter__.return_value = mock_instance
    mock_context.__exit__.return_value = None

    with patch("src.core.tools.DDGS", return_value=mock_context) as mock_ddgs:
        response = _query_ddgs("osprey", region="us-en", max_results=3, backend="auto", timeout=15)

    mock_ddgs.assert_called_once_with(timeout=15)
    mock_instance.text.assert_called_once_with("osprey", region="us-en", max_results=3, backend="auto")
    assert len(response) == MAX_WEB_SEARCH_RESPONSE_CHARS


def test_web_search_redacts_error_text_validates_config_and_trims_dedup(caplog: pytest.LogCaptureFixture) -> None:
    """web_search omits raw error text in warnings, validates positive ints, and trims duplicate candidates."""
    clear_web_search_cache()
    with (
        caplog.at_level(logging.WARNING),
        patch("src.core.tools._query_ddgs", side_effect=TimeoutError("https://example.com/?q=secret-token timeout")),
    ):
        outcome = web_search.invoke({"search_query": "timeout secret"})
    assert outcome["status"] == "network_error"
    assert "error_type=TimeoutError" in caplog.text
    assert "secret-token" not in caplog.text

    clear_web_search_cache()
    with patch("src.core.tools.get_params", return_value={"max_results": True, "timeout": 15}):
        with pytest.raises(ConfigurationError, match="max_results"):
            web_search.invoke({"search_query": "LangGraph"})

    with patch("src.core.tools.get_params", return_value={"max_results": 5, "timeout": 0}):
        with pytest.raises(ConfigurationError, match="timeout"):
            web_search.invoke({"search_query": "LangGraph"})

    clear_web_search_cache()
    with patch("src.core.tools._query_ddgs", return_value="") as mock_query:
        web_search.invoke({"search_query": "  LangGraph  "})
    assert mock_query.call_count == 2
    assert mock_query.call_args_list[0].kwargs["search_query"] == "LangGraph"


def test_web_search_validates_cache_region_blank_and_redacts_unexpected_errors(caplog: pytest.LogCaptureFixture) -> None:
    """_get_web_search_cache validates config, web_search rejects blank region / skips blank queries, and errors redact raw text."""
    _get_web_search_cache.cache_clear()
    try:
        for bad_caching, pattern in (
            (["bad"], "mapping"),
            ({"web_search_max_entries": True}, "web_search_max_entries"),
            ({"web_search_ttl_seconds": -1}, "web_search_ttl_seconds"),
        ):
            with patch("src.core.tools.get_params", return_value=bad_caching):
                with pytest.raises(ConfigurationError, match=pattern):
                    _get_web_search_cache()
            _get_web_search_cache.cache_clear()
    finally:
        _get_web_search_cache.cache_clear()

    clear_web_search_cache()
    with patch("src.core.tools._query_ddgs") as mock_query:
        blank_result = web_search.invoke({"search_query": "   "})
    assert blank_result == {"status": "no_results", "query": "", "response": ""}
    mock_query.assert_not_called()

    with patch("src.core.tools.get_params", return_value={"region": None, "max_results": 5, "timeout": 15}):
        with pytest.raises(ConfigurationError, match="region"):
            web_search.invoke({"search_query": "LangGraph"})

    with patch("src.core.tools.get_params", return_value={"region": "   ", "max_results": 5, "timeout": 15}):
        with pytest.raises(ConfigurationError, match="region"):
            web_search.invoke({"search_query": "LangGraph"})

    caplog.clear()
    with (
        caplog.at_level(logging.INFO),
        patch("src.core.tools._query_ddgs", side_effect=RuntimeError("no results found https://example.com/?token=leak-info")),
    ):
        outcome = web_search.invoke({"search_query": "leak check"})
    assert outcome["status"] == "no_results"
    assert "leak-info" not in caplog.text

    caplog.clear()
    with (
        caplog.at_level(logging.ERROR),
        patch("src.core.tools._query_ddgs", side_effect=RuntimeError("unexpected https://example.com/?token=secret-err")),
    ):
        with pytest.raises(Exception, match="unexpected"):
            web_search.invoke({"search_query": "err check"})
    assert "error_type=RuntimeError" in caplog.text
    assert "secret-err" not in caplog.text

    for bad_config, match in (
        ("invalid", "mapping"),
        ("region", "mapping"),
        ({"max_results": MAX_WEB_SEARCH_RESULTS + 1, "timeout": 15}, "max_results"),
        ({"max_results": 5, "timeout": MAX_WEB_SEARCH_TIMEOUT_SECONDS + 1}, "timeout"),
    ):
        with patch("src.core.tools.get_params", return_value=bad_config):
            with pytest.raises(ConfigurationError, match=match):
                web_search.invoke({"search_query": "LangGraph"})
