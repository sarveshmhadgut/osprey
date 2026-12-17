"""
Configures application-wide logging with rotating file handlers.
"""

import logging
import os
import sys
from datetime import UTC, datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

ROOT_DIRPATH: Path = Path(__file__).resolve().parents[2]
if str(ROOT_DIRPATH) not in sys.path:
    sys.path.insert(0, str(ROOT_DIRPATH))

from src.exception import MyException

LOGS_DIRNAME: str = "logs"


def get_current_timestamp() -> str:
    """Return the current UTC timestamp formatted as DD-Mon-YY_HH-MM-SS."""
    return datetime.now(UTC).strftime("%d-%b-%y_%H-%M-%S")


LOG_FILENAME: str = f"{get_current_timestamp()}.log"
MAX_BYTES: int = 5 * 1024 * 1024  # 5 MB
BACKUP_COUNT: int = 4
LOGS_DIRPATH: Path = ROOT_DIRPATH / LOGS_DIRNAME
LOG_FILEPATH: Path = LOGS_DIRPATH / LOG_FILENAME


def config_logger() -> None:
    """Configure global logging with a rotating file handler and stdout stream handler."""
    try:
        logger: logging.Logger = logging.getLogger()
        logger.setLevel(logging.INFO)

        log_format: logging.Formatter = logging.Formatter("[ %(asctime)s ] %(name)s - %(filename)s - %(levelname)s - %(message)s")

        has_file_handler: bool = any(isinstance(handler, RotatingFileHandler) for handler in logger.handlers)
        has_stream_handler: bool = any(
            isinstance(handler, logging.StreamHandler) and not isinstance(handler, RotatingFileHandler) for handler in logger.handlers
        )

        if not has_file_handler and os.environ.get("OSPREY_DISABLE_FILE_LOGGING") != "1":
            try:
                os.makedirs(LOGS_DIRPATH, exist_ok=True)
                file_handler: RotatingFileHandler = RotatingFileHandler(
                    str(LOG_FILEPATH),
                    maxBytes=MAX_BYTES,
                    backupCount=BACKUP_COUNT,
                    encoding="utf-8",
                )
                file_handler.setLevel(logging.INFO)
                file_handler.setFormatter(log_format)
                logger.addHandler(file_handler)
            except OSError:
                pass

        if not has_stream_handler:
            stream_handler: logging.StreamHandler = logging.StreamHandler(sys.stdout)
            stream_handler.setLevel(logging.INFO)
            stream_handler.setFormatter(log_format)
            logger.addHandler(stream_handler)
    except Exception as e:
        raise MyException(e, sys) from e


config_logger()


for _noisy_logger in ("google_genai", "google_genai.models", "httpx", "httpx2", "httpcore", "urllib3"):
    logging.getLogger(_noisy_logger).setLevel(logging.WARNING)


__all__: list[str] = [
    "config_logger",
    "logging",
]
