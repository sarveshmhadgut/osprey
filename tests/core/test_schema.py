"""Unit tests for src.core.schema."""

import pytest
from pydantic import ValidationError

from src.core.schema import QueryRoutingSchema, State


def test_schema_models_validate_defaults() -> None:
    """State and QueryRoutingSchema validate required fields and defaults."""
    state = State(user_query="What is osprey?")
    assert state.user_query == "What is osprey?"
    route = QueryRoutingSchema(query_routing="direct_generation")
    assert route.query_routing == "direct_generation"


def test_state_defaults() -> None:
    """State initializes expected defaults for query routing and response."""
    state = State(user_query="What is Self-RAG?")
    assert state.user_query == "What is Self-RAG?"
    assert state.query_routing == "direct_generation"
    assert state.generated_response == ""


def test_state_rejects_blank_user_query() -> None:
    """State rejects whitespace-only user_query strings."""
    with pytest.raises(ValidationError, match="blank"):
        State(user_query="   \t\n")
