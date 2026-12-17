"""Auto-generate or verify the LangGraph Mermaid workflow diagram in README.md."""

import argparse
import re
import sys
from pathlib import Path

ROOT: Path = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.graph import workflow

START_MARKER: str = "<!-- WORKFLOW_DIAGRAM_START -->"
END_MARKER: str = "<!-- WORKFLOW_DIAGRAM_END -->"
README_PATH: Path = ROOT / "README.md"


def render_workflow_mermaid() -> str:
    """Render the compiled LangGraph workflow as a 2-space indented Mermaid block."""
    mermaid_source: str = workflow.get_graph(xray=True).draw_mermaid().replace("\t", "  ").rstrip()
    return f"```mermaid\n{mermaid_source}\n```"


def sync_readme_diagram(readme_path: Path = README_PATH, *, check_only: bool = False) -> bool:
    """Update or verify the Mermaid workflow block inside README.md.

    Args:
        readme_path (Path): Target README file containing diagram markers.
        check_only (bool): If True, return False instead of writing when out of sync.

    Returns:
        bool: True if README.md is up to date (or was updated), False if check_only failed.
    """
    content: str = readme_path.read_text(encoding="utf-8")
    pattern: re.Pattern[str] = re.compile(
        rf"({re.escape(START_MARKER)}\n)(.*?)(\n{re.escape(END_MARKER)})",
        flags=re.DOTALL,
    )
    match: re.Match[str] | None = pattern.search(content)
    if match is None:
        raise ValueError(f"Missing {START_MARKER} / {END_MARKER} markers in {readme_path}")

    rendered_block: str = render_workflow_mermaid()
    if match.group(2) == rendered_block:
        return True
    if check_only:
        return False

    updated_content: str = pattern.sub(lambda m: f"{m.group(1)}{rendered_block}{m.group(3)}", content, count=1)
    readme_path.write_text(updated_content, encoding="utf-8")
    return True


def main() -> int:
    """CLI entry point for updating or checking the README workflow diagram."""
    parser = argparse.ArgumentParser(description="Update or verify the README.md workflow Mermaid diagram.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if README.md diagram is out of date.")
    parsed_args = parser.parse_args()

    is_current: bool = sync_readme_diagram(check_only=parsed_args.check)
    if not is_current:
        print("README.md workflow diagram is out of date. Run: uv run python -m src.util.update_workflow_diagram", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__: list[str] = ["main", "render_workflow_mermaid", "sync_readme_diagram"]
