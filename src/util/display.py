"""
display.py: Terminal visual display, separator lines, and header formatting utilities.
"""

import shutil
import sys
from pathlib import Path

from rich.console import Console
from rich.theme import Theme
from termcolor import colored

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exception import MyException
from src.logger import logging

try:
    theme: Theme = Theme(
        {
            "json.key": "#c1a2ff",
            "json.string": "#FCCEA1",
            "json.number": "#A1C4FD",
            "json.boolean": "#A6F5D8",
            "json.null": "#ffb3ba",
        }
    )

    console: Console = Console(
        theme=theme,
        force_terminal=True,
        force_jupyter=False,
        color_system="truecolor",
    )

except Exception as e:
    logging.info(f"Failed to initialize display module dependencies: {e}")
    raise MyException(e, sys) from e


def get_terminal_width(fallback: int = 80) -> int:
    """Return the terminal column width, or `fallback` if unavailable."""
    try:
        if fallback <= 0:
            raise ValueError("fallback must be greater than zero")

        width: int = shutil.get_terminal_size(fallback=(fallback, 24)).columns
        return width
    except Exception as e:
        logging.info(f"Failed to determine terminal width: {e}")
        raise MyException(e, sys) from e


def print_divider(
    width: int | None = None,
    char: str = "_",
    color: str = "grey",
) -> None:
    """Print a terminal-width horizontal divider line."""
    try:
        if not char:
            raise ValueError("char cannot be empty")

        terminal_width: int = width if width is not None and width > 0 else get_terminal_width()
        print(colored(char * terminal_width, color))

    except Exception as e:
        logging.info(f"Failed to print divider: {e}")
        raise MyException(e, sys) from e


def print_header(
    title: str,
    width: int | None = None,
    text_color: str = "blue",
    line_color: str = "grey",
) -> None:
    """Print a centered title surrounded by horizontal divider lines.

    Args:
        title (str): Title text to display centered in the terminal.
        width (int | None, optional): Total display width. Defaults to detected terminal width.
        text_color (str, optional): Termcolor color name for the title text. Defaults to "blue".
        line_color (str, optional): Termcolor color name for the divider lines. Defaults to "grey".

    Returns:
        None

    Raises:
        MyException: If title is None or printing header fails.
    """
    try:
        if title is None:
            raise ValueError("title cannot be None")

        terminal_width: int = width if width is not None and width > 0 else get_terminal_width()
        divider: str = colored("_" * terminal_width, line_color)
        centered_title: str = colored(title.center(terminal_width), text_color)

        print(divider, centered_title)

    except Exception as e:
        logging.info(f"Failed to print header: {e}")
        raise MyException(e, sys) from e


__all__: list[str] = [
    "get_terminal_width",
    "print_divider",
    "print_header",
]
