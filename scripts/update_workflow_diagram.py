"""Auto-generate or verify the LangGraph Mermaid workflow diagram in README.md."""

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from langchain_core.runnables.graph import CurveStyle, NodeStyles

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.graph import workflow

START_MARKER: str = "<!-- WORKFLOW_DIAGRAM_START -->"
END_MARKER: str = "<!-- WORKFLOW_DIAGRAM_END -->"
README_PATH: Path = ROOT / "README.md"

WORKFLOW_CURVE_STYLE: CurveStyle = CurveStyle.LINEAR
WORKFLOW_NODE_STYLES: NodeStyles = NodeStyles(
    default="fill:#221834,stroke:#B5A3FF,color:#E0E8FF,font-weight:bold,rx:8px,ry:8px",
    first="fill:#AF87FF,stroke:#140e20,color:#140e20,font-weight:bold,rx:8px,ry:8px",
    last="fill:#AF87FF,stroke:#140e20,color:#140e20,font-weight:bold,rx:8px,ry:8px",
)

WORKFLOW_FRONTMATTER_CONFIG: dict[str, Any] = {
    "config": {
        "theme": "base",
        "look": "classic",
        "flowchart": {
            "htmlLabels": False,
        },
        "themeVariables": {
            "darkMode": True,
            "fontFamily": "Satoshi, arial, helvetica, sans-serif",
            "fontSize": "11px",
            "background": "#000000",
            "primaryColor": "#221834",
            "primaryTextColor": "#E0E8FF",
            "primaryBorderColor": "#B5A3FF",
            "lineColor": "#B5A3FF",
            "edgeLabelBackground": "#0C0814",
            "tertiaryColor": "#0C0814",
            "tertiaryTextColor": "#E0E8FF",
            "clusterBkg": "#1C1914",
            "clusterBorder": "#A19787",
            "titleColor": "#E0E8FF",
            "textColor": "#E0E8FF",
        },
    }
}


def render_workflow_mermaid() -> str:
    """Render the compiled LangGraph workflow as a 2-space indented Mermaid block."""
    mermaid_source: str = (
        workflow.get_graph(xray=True)
        .draw_mermaid(
            curve_style=WORKFLOW_CURVE_STYLE,
            node_colors=WORKFLOW_NODE_STYLES,
            frontmatter_config=WORKFLOW_FRONTMATTER_CONFIG,
        )
        .replace("&nbsp;", " ")
        .replace("\t", "  ")
        .rstrip()
    )
    mermaid_source = re.sub(r"(\\3a__start__)\(<p>__start__</p>\)", r"\1([<p>__start__</p>]):::first", mermaid_source)
    mermaid_source = re.sub(r"(\\3a__end__)\(<p>__end__</p>\)", r"\1([<p>__end__</p>]):::last", mermaid_source)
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

    updated_content: str = pattern.sub(lambda diagram_match: f"{diagram_match.group(1)}{rendered_block}{diagram_match.group(3)}", content, count=1)
    readme_path.write_text(updated_content, encoding="utf-8")
    return True


def main() -> int:
    """CLI entry point for updating or checking the README workflow diagram."""
    parser = argparse.ArgumentParser(description="Update or verify the README.md workflow Mermaid diagram.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if README.md diagram is out of date.")
    parsed_args = parser.parse_args()

    is_current: bool = sync_readme_diagram(check_only=parsed_args.check)
    if not is_current:
        print("README.md workflow diagram is out of date. Run: uv run python -m scripts.update_workflow_diagram", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__: list[str] = [
    "WORKFLOW_CURVE_STYLE",
    "WORKFLOW_FRONTMATTER_CONFIG",
    "WORKFLOW_NODE_STYLES",
    "main",
    "render_workflow_mermaid",
    "sync_readme_diagram",
]
