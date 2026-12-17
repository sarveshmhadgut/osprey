"""Pytest configuration for offline, isolated test execution."""

import os

import pytest

os.environ["OSPREY_DISABLE_FILE_LOGGING"] = "1"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["ANONYMIZED_TELEMETRY"] = "false"
os.environ["GOOGLE_API_KEY"] = "goofy-ahh-google-key"
os.environ["LANGCHAIN_API_KEY"] = "goofy-ahh-langchain-key"


@pytest.fixture(autouse=True, scope="session")
def _isolate_test_environment() -> None:
    """Disable telemetry, file logging, and live API keys during pytest runs."""
    os.environ["OSPREY_DISABLE_FILE_LOGGING"] = "1"
    os.environ["LANGCHAIN_TRACING_V2"] = "false"
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["ANONYMIZED_TELEMETRY"] = "false"
    os.environ["GOOGLE_API_KEY"] = "goofy-ahh-google-key"
    os.environ["LANGCHAIN_API_KEY"] = "goofy-ahh-langchain-key"
