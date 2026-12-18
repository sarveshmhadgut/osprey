"""Unit tests for scripts.update_workflow_diagram."""

from pathlib import Path

from scripts.update_workflow_diagram import END_MARKER, START_MARKER, render_workflow_mermaid, sync_readme_diagram


def test_render_workflow_mermaid_returns_fenced_block() -> None:
    """render_workflow_mermaid wraps the graph in a mermaid code fence."""
    rendered = render_workflow_mermaid()
    assert rendered.startswith("```mermaid\n")
    assert rendered.endswith("\n```")


def test_sync_readme_diagram_updates_and_checks(tmp_path: Path) -> None:
    """sync_readme_diagram detects stale blocks under check_only and updates them."""
    readme = tmp_path / "README.md"
    readme.write_text(f"# osprey\n\n{START_MARKER}\nstale\n{END_MARKER}\n", encoding="utf-8")

    assert sync_readme_diagram(readme, check_only=True) is False
    assert sync_readme_diagram(readme, check_only=False) is True
    assert sync_readme_diagram(readme, check_only=True) is True
    assert "```mermaid" in readme.read_text(encoding="utf-8")


def test_render_workflow_mermaid_sets_high_contrast_theme() -> None:
    """render_workflow_mermaid emits explicit node text colors and dark-safe theme config."""
    rendered = render_workflow_mermaid()
    assert "theme: base" in rendered
    assert "look: classic" in rendered
    assert "curve: linear" in rendered
    assert "htmlLabels: false" in rendered
    assert "&nbsp;" not in rendered
    assert "darkMode: true" in rendered
    assert "lineColor: '#B5A3FF'" in rendered
    assert "clusterBkg: '#1C1914'" in rendered
    assert "clusterBorder: '#A19787'" in rendered
    assert "classDef default fill:#221834,stroke:#B5A3FF,color:#E0E8FF,font-weight:bold,rx:8px,ry:8px" in rendered
    assert "classDef first fill:#AF87FF,stroke:#140e20,color:#140e20,font-weight:bold,rx:8px,ry:8px" in rendered
    assert "classDef last fill:#AF87FF,stroke:#140e20,color:#140e20,font-weight:bold,rx:8px,ry:8px" in rendered
    assert "#f2f0ff" not in rendered


def test_render_workflow_mermaid_styles_subgraph_start_and_end() -> None:
    """render_workflow_mermaid applies pill shape and first/last styles to subgraph start/end nodes."""
    rendered = render_workflow_mermaid()
    assert "web_search\\3a__start__([<p>__start__</p>]):::first" in rendered
    assert "web_search\\3a__end__([<p>__end__</p>]):::last" in rendered
