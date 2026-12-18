import logging
from logging.handlers import RotatingFileHandler
from unittest.mock import patch

import pytest
from pytest import MonkeyPatch

from src.logger import LOGS_DIRPATH, config_logger


def test_config_logger_idempotent_and_noisy_levels(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("OSPREY_DISABLE_FILE_LOGGING", "1")
    root_logger = logging.getLogger()

    config_logger()
    after_first_count = len(root_logger.handlers)
    config_logger()

    assert len(root_logger.handlers) == after_first_count
    assert not any(isinstance(handler, RotatingFileHandler) for handler in root_logger.handlers)
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("google_genai").level == logging.WARNING


def test_config_logger_redacts_file_handler_oserror(
    monkeypatch: MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """File-logging OSError prints only error_type to stderr and still attaches stdout handler."""
    monkeypatch.delenv("OSPREY_DISABLE_FILE_LOGGING", raising=False)
    root_logger = logging.getLogger()
    original_handlers = list(root_logger.handlers)
    try:
        root_logger.handlers.clear()
        with patch("src.logger.os.makedirs", side_effect=OSError("secret-log-detail")):
            config_logger()
        captured_stderr = capsys.readouterr().err
        assert "error_type=OSError" in captured_stderr
        assert "secret-log-detail" not in captured_stderr
        assert str(LOGS_DIRPATH) not in captured_stderr
        assert any(isinstance(handler, logging.StreamHandler) and not isinstance(handler, RotatingFileHandler) for handler in root_logger.handlers)
    finally:
        root_logger.handlers[:] = original_handlers
