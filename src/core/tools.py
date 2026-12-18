"""
tools.py: External tool definitions for web search and retrieval augmentation.
"""

import math
import re
import sys
from functools import lru_cache
from typing import Any

from ddgs import DDGS
from langchain_core.tools import tool

from src.config import get_params
from src.exception import ConfigurationError, MyException
from src.logger import logging
from src.util.cache import TTLCache

DEFAULT_REGION: str = "us-en"
DEFAULT_MAX_RESULTS: int = 5
DEFAULT_TIMEOUT: int = 15
MAX_WEB_SEARCH_RESPONSE_CHARS: int = 12_000
MAX_WEB_SEARCH_RESULTS: int = 50
MAX_WEB_SEARCH_TIMEOUT_SECONDS: int = 120

NO_RESULTS_INDICATORS: tuple[str, ...] = (
    "no results found",
    "no good duckduckgo search result was found",
)

TRANSIENT_NETWORK_INDICATORS: tuple[str, ...] = (
    "dnserror",
    "connectionerror",
    "connecterror",
    "connection refused",
    "timeout",
    "ratelimit",
    "429",
    "too many requests",
    "name resolution",
    "no records found",
    "ssl error",
    "max retries exceeded",
)


@lru_cache(maxsize=1)
def _get_web_search_cache() -> TTLCache[dict[str, Any]]:
    """Lazily initialize and return the TTL cache for DuckDuckGo web search results."""
    raw_caching: Any = get_params("caching")
    if raw_caching is None:
        caching_config: dict[str, Any] = {}
    elif isinstance(raw_caching, dict):
        caching_config = raw_caching
    else:
        raise ConfigurationError("Configured 'caching' section must be a mapping.", sys)
    raw_max_entries: Any = caching_config["web_search_max_entries"] if "web_search_max_entries" in caching_config else 256
    raw_ttl_seconds: Any = caching_config["web_search_ttl_seconds"] if "web_search_ttl_seconds" in caching_config else 600
    if isinstance(raw_max_entries, bool) or not isinstance(raw_max_entries, int) or raw_max_entries < 0:
        raise ConfigurationError(f"caching/web_search_max_entries must be a non-negative integer, got {raw_max_entries!r}.", sys)
    if (
        isinstance(raw_ttl_seconds, bool)
        or not isinstance(raw_ttl_seconds, (int, float))
        or not math.isfinite(float(raw_ttl_seconds))
        or float(raw_ttl_seconds) < 0
    ):
        raise ConfigurationError(f"caching/web_search_ttl_seconds must be a finite non-negative number, got {raw_ttl_seconds!r}.", sys)
    return TTLCache(
        max_entries=raw_max_entries,
        ttl_seconds=float(raw_ttl_seconds),
        enabled=bool(caching_config.get("enabled", True)),
    )


QUESTION_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:how\s+(?:does|do|can|is|are)\s+(?:the\s+)?|what\s+(?:is|are)\s+(?:the\s+)?|"
        r"why\s+(?:is|are|do|does)\s+(?:the\s+)?|tell\s+me\s+about\s+(?:the\s+)?|"
        r"explain\s+(?:the\s+)?|describe\s+(?:the\s+)?)",
        re.IGNORECASE,
    ),
    re.compile(r"(?:\s+work|\s+function|\s+operate|\s+meaning)?\s*\?*$", re.IGNORECASE),
)


def simplify_search_query(query: str) -> str:
    """Strip conversational question prefixes and punctuation into search keywords."""
    clean_query: str = query.strip()
    for pattern in QUESTION_PREFIX_PATTERNS:
        clean_query = pattern.sub("", clean_query).strip()
    clean_query = re.sub(r"[^\w\s-]", " ", clean_query)
    clean_query = re.sub(r"\s+", " ", clean_query).strip()
    return clean_query if clean_query else query


def _query_ddgs(
    search_query: str,
    region: str,
    max_results: int,
    backend: str = "auto",
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """Run a DDGS text query and return snippets joined by newlines."""
    with DDGS(timeout=timeout) as ddgs:
        raw_results: Any = ddgs.text(
            search_query,
            region=region,
            max_results=max_results,
            backend=backend,
        )

    if isinstance(raw_results, str):
        return raw_results.strip()[:MAX_WEB_SEARCH_RESPONSE_CHARS]
    if isinstance(raw_results, list):
        snippets: list[str] = [
            str(item.get("body", item.get("description", item))).strip() if isinstance(item, dict) else str(item).strip()
            for item in raw_results
            if item
        ]
        return "\n\n".join(snippet for snippet in snippets if snippet)[:MAX_WEB_SEARCH_RESPONSE_CHARS]
    return str(raw_results).strip()[:MAX_WEB_SEARCH_RESPONSE_CHARS] if raw_results is not None else ""


def clear_web_search_cache() -> int:
    """Clear cached DuckDuckGo web search results and return evicted entry count."""
    cleared: int = _get_web_search_cache().clear()
    logging.info(f"Cleared {cleared} cached web search entries.")
    return cleared


def get_web_search_cache_stats() -> dict[str, Any]:
    """Return telemetry metrics for the DuckDuckGo web search TTL cache."""
    return _get_web_search_cache().stats()


@tool(name_or_callable="web_search")
def web_search(search_query: str) -> dict[str, Any]:
    """Search the web for information related to a query using DuckDuckGo.

    Args:
        search_query (str): The search query to look up on the web.

    Returns:
        dict[str, Any]: A dictionary containing the query, execution status, and response content.

    Raises:
        MyException: If the web search process fails.
    """
    normalized_query: str = ""
    try:
        normalized_query = search_query.strip()
        logging.info(f"Executing web_search tool (query_len={len(normalized_query)})...")
        if not normalized_query:
            logging.info("Skipping web search for blank query.")
            return {
                "status": "no_results",
                "query": "",
                "response": "",
            }

        raw_web_search_config: Any = get_params("web_search")
        if raw_web_search_config is None:
            web_search_config: dict[str, Any] = {}
        elif isinstance(raw_web_search_config, dict):
            web_search_config = raw_web_search_config
        else:
            raise ConfigurationError("Configured 'web_search' section must be a mapping.", sys)
        raw_region: Any = web_search_config["region"] if "region" in web_search_config else DEFAULT_REGION
        if not isinstance(raw_region, str) or not raw_region.strip():
            raise ConfigurationError(f"web_search/region must be a non-empty string, got {raw_region!r}.", sys)
        region: str = raw_region.strip()
        raw_max_results: Any = web_search_config["max_results"] if "max_results" in web_search_config else DEFAULT_MAX_RESULTS
        raw_timeout: Any = web_search_config["timeout"] if "timeout" in web_search_config else DEFAULT_TIMEOUT
        if (
            isinstance(raw_max_results, bool)
            or not isinstance(raw_max_results, int)
            or raw_max_results <= 0
            or raw_max_results > MAX_WEB_SEARCH_RESULTS
        ):
            raise ConfigurationError(
                f"web_search/max_results must be an integer between 1 and {MAX_WEB_SEARCH_RESULTS}, got {raw_max_results!r}.",
                sys,
            )
        if isinstance(raw_timeout, bool) or not isinstance(raw_timeout, int) or raw_timeout <= 0 or raw_timeout > MAX_WEB_SEARCH_TIMEOUT_SECONDS:
            raise ConfigurationError(
                f"web_search/timeout must be an integer between 1 and {MAX_WEB_SEARCH_TIMEOUT_SECONDS}, got {raw_timeout!r}.",
                sys,
            )
        max_results: int = raw_max_results
        timeout: int = raw_timeout

        cache: TTLCache[dict[str, Any]] = _get_web_search_cache()
        cache_key: tuple[str, str, int] = (normalized_query.lower(), region.lower(), max_results)
        cached_result: dict[str, Any] | None = cache.get(cache_key)
        if cached_result is not None:
            logging.info(f"Web search cache hit (query_len={len(normalized_query)}).")
            return dict(cached_result)

        candidate_queries: list[str] = [normalized_query]
        simplified: str = simplify_search_query(normalized_query)
        if simplified and simplified.lower() != normalized_query.lower():
            candidate_queries.append(simplified)

        response_text: str = ""
        valid_response: bool = False
        successful_query: str = normalized_query
        last_network_error: Exception | None = None

        for query_candidate in candidate_queries:
            for backend in ("auto", "lite"):
                try:
                    candidate_response: str = _query_ddgs(
                        search_query=query_candidate,
                        region=region,
                        max_results=max_results,
                        backend=backend,
                        timeout=timeout,
                    )
                    if candidate_response and not any(indicator in candidate_response.lower() for indicator in NO_RESULTS_INDICATORS):
                        response_text = candidate_response
                        valid_response = True
                        successful_query = query_candidate
                        last_network_error = None
                        break
                except Exception as search_error:
                    error_message_lower: str = str(search_error).lower()
                    if any(indicator in error_message_lower for indicator in NO_RESULTS_INDICATORS):
                        continue
                    if any(indicator in error_message_lower for indicator in TRANSIENT_NETWORK_INDICATORS):
                        last_network_error = search_error
                        continue
                    raise search_error

            if valid_response:
                break

        # If network failures occurred and no valid response was obtained, report network_error
        if not valid_response and last_network_error is not None:
            logging.warning(
                f"Web search encountered transient network failure (query_len={len(normalized_query)}, "
                f"error_type={type(last_network_error).__name__}). Gracefully returning empty search context."
            )
            return {
                "status": "network_error",
                "query": normalized_query,
                "response": "",
            }

        # Treat empty search results or negative indicator strings as empty context
        if not valid_response:
            logging.info(f"No web search results found (query_len={len(normalized_query)}).")
            return {
                "status": "no_results",
                "query": normalized_query,
                "response": "",
            }

        logging.info(f"Finished executing web_search tool (query_len={len(successful_query)}).")
        result_payload: dict[str, Any] = {
            "status": "success",
            "query": successful_query,
            "response": response_text,
        }
        _get_web_search_cache().set(cache_key, dict(result_payload))
        return result_payload

    except MyException:
        raise
    except Exception as e:
        error_message: str = str(e).strip().lower()
        if any(indicator in error_message for indicator in NO_RESULTS_INDICATORS):
            logging.info(f"No web search results found (query_len={len(normalized_query)}, error_type={type(e).__name__}).")
            return {
                "status": "no_results",
                "query": normalized_query,
                "response": "",
            }

        # Catch transient DNS, timeouts, or rate limits without crashing the graph
        if any(indicator in error_message for indicator in TRANSIENT_NETWORK_INDICATORS):
            logging.warning(
                f"Web search encountered transient network failure (query_len={len(normalized_query)}, "
                f"error_type={type(e).__name__}). Gracefully returning empty search context."
            )
            return {
                "status": "network_error",
                "query": normalized_query,
                "response": "",
            }

        logging.error(f"Failed to execute web_search tool (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


__all__: list[str] = [
    "clear_web_search_cache",
    "get_web_search_cache_stats",
    "simplify_search_query",
    "web_search",
]
