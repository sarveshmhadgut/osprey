import logging
import re
from logging.handlers import RotatingFileHandler

from pytest import MonkeyPatch

from src.logger import config_logger, get_current_timestamp


def test_get_current_timestamp_format() -> None:
    timestamp = get_current_timestamp()
    assert re.match(r"^\d{2}-[A-Za-z]{3}-\d{2}_\d{2}-\d{2}-\d{2}$", timestamp)


def test_config_logger_idempotent_and_noisy_levels(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("OSPREY_DISABLE_FILE_LOGGING", "1")
    root_logger = logging.getLogger()
    before_count = len(root_logger.handlers)

    config_logger()
    config_logger()

    after_count = len(root_logger.handlers)
    assert after_count >= before_count
    assert not any(isinstance(handler, RotatingFileHandler) for handler in root_logger.handlers[before_count:])
    assert logging.getLogger("httpx").level == logging.WARNING
    assert logging.getLogger("google_genai").level == logging.WARNING
