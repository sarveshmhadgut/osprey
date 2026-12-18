"""
display.py: Terminal console theming utilities.
"""

import sys

from rich.console import Console
from rich.theme import Theme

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
    logging.error(f"Failed to initialize display module dependencies (error_type={type(e).__name__}).")
    raise MyException(e, sys) from e


__all__: list[str] = [
    "console",
    "theme",
]
