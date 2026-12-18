"""
Custom exception definitions and error formatting utilities.
"""

import types
from collections.abc import Mapping
from typing import Any


def error_message_detail(error: Exception | str, error_detail: types.ModuleType) -> str:
    """Format an error message with the source filename and line number from `error_detail.exc_info()`."""
    _, _, exception_traceback = error_detail.exc_info()
    source_filename: str = "unknown"
    line_number: int = -1
    if exception_traceback is not None:
        source_filename = exception_traceback.tb_frame.f_code.co_filename
        line_number = exception_traceback.tb_lineno

    return f"Error in {source_filename} at line {line_number}: {error}"


class MyException(Exception):
    """Base custom application exception with traceback and file context."""

    def __init__(self, error_message: Exception | str, error_detail: types.ModuleType) -> None:
        """Initialize the exception with traceback file and line context."""
        super().__init__(str(error_message))
        self.error_message: str = error_message_detail(error_message, error_detail=error_detail)

    def __str__(self) -> str:
        """Return the formatted error message."""
        return self.error_message


class ConfigurationError(MyException):
    """Raised when configuration loading, parsing, or validation fails."""


class DocumentParsingError(MyException):
    """Raised when parsing or extracting documents (PDF, Markdown, TXT) fails."""


class EmbeddingError(MyException):
    """Raised when embedding model initialization or vector generation fails."""


class ValidationError(MyException):
    """Raised when input parameters, thresholds, or dimensions fail validation."""


class WorkflowCancelledError(Exception):
    """Raised when an in-flight LangGraph workflow execution is cancelled by the client."""


def raise_if_cancelled(config: Mapping[str, Any] | None) -> None:
    """Raise `WorkflowCancelledError` if `configurable.cancel_event` in `config` is set."""
    if not config:
        return
    configurable: Mapping[str, Any] = config.get("configurable") or {}
    cancel_event: Any = configurable.get("cancel_event")
    if cancel_event is not None and callable(getattr(cancel_event, "is_set", None)) and cancel_event.is_set():
        raise WorkflowCancelledError("Workflow execution cancelled by client.")


__all__: list[str] = [
    "ConfigurationError",
    "DocumentParsingError",
    "EmbeddingError",
    "MyException",
    "ValidationError",
    "WorkflowCancelledError",
    "error_message_detail",
    "raise_if_cancelled",
]
