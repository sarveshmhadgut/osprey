"""Unit tests for src.exception."""

import sys
import threading

import pytest

from src.exception import (
    ConfigurationError,
    DocumentParsingError,
    EmbeddingError,
    MyException,
    ValidationError,
    WorkflowCancelledError,
    error_message_detail,
    raise_if_cancelled,
)


def test_error_message_detail_outside_and_inside_except() -> None:
    """error_message_detail returns formatted context both with and without active traceback."""
    outside = error_message_detail("boom", error_detail=sys)
    assert "unknown" in outside
    assert "-1" in outside
    assert "boom" in outside

    try:
        raise ValueError("inside")
    except ValueError as value_error:
        formatted = error_message_detail(value_error, error_detail=sys)
    assert "test_exception.py" in formatted
    assert "inside" in formatted


def test_custom_exception_hierarchy_and_str() -> None:
    """Domain exceptions inherit from MyException and format error messages cleanly."""
    for exc_type in (ConfigurationError, DocumentParsingError, EmbeddingError, ValidationError):
        instance = exc_type("bad state", sys)
        assert isinstance(instance, MyException)
        assert "bad state" in str(instance)


def test_raise_if_cancelled_respects_cancel_event() -> None:
    """raise_if_cancelled passes when unset and raises WorkflowCancelledError when set."""
    raise_if_cancelled(None)
    raise_if_cancelled({})

    event = threading.Event()
    raise_if_cancelled({"configurable": {"cancel_event": event}})

    event.set()
    with pytest.raises(WorkflowCancelledError, match="cancelled"):
        raise_if_cancelled({"configurable": {"cancel_event": event}})
