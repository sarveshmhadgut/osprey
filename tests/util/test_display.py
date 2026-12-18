"""Unit tests for src.util.display."""

from rich.console import Console
from rich.theme import Theme

from src.util.display import console, theme


def test_display_exports_configured_console_and_theme() -> None:
    """display exposes a Rich Console configured with the repository Theme."""
    assert isinstance(theme, Theme)
    assert isinstance(console, Console)
    assert "json.key" in theme.styles
