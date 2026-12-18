"""Unit tests for src.config."""

from pathlib import Path
from unittest.mock import patch

import pytest

from src.config import ROOT, _read_yaml_dict, get_app_paths, get_params, get_prompts
from src.exception import ConfigurationError


def test_config_loaders_return_expected_values() -> None:
    """get_params and get_prompts load configured RAG and prompt values."""
    params = get_params()
    assert isinstance(params, dict)
    assert isinstance(get_params("llm"), dict)
    assert get_params("nonexistent/nested/key", "fallback") == "fallback"

    prompts = get_prompts()
    assert isinstance(prompts, dict)
    assert isinstance(get_prompts("query_routing/system"), str)
    assert get_prompts("nonexistent/nested/key", "default") == "default"
    assert "{user_query}" in str(get_prompts("support_evaluation/human", ""))
    assert "{retrieved_context}" in str(get_prompts("support_evaluation/human", ""))


def test_get_app_paths_resolves_canonical_directories() -> None:
    """get_app_paths resolves repository config, documents, artifacts, and persistence paths."""
    app_paths = get_app_paths()
    assert app_paths.root == ROOT
    assert app_paths.params_file == (ROOT / "config" / "params.yml").resolve()
    assert app_paths.prompts_file == (ROOT / "config" / "prompts.yml").resolve()
    assert app_paths.documents_dirpath == (app_paths.files_dirpath / "documents").resolve()
    assert app_paths.artifacts_dirpath.is_relative_to(app_paths.files_dirpath)
    assert app_paths.persist_dirpath.is_relative_to(ROOT)


def test_read_yaml_dict_handles_missing_and_non_dict_yaml(tmp_path: Path) -> None:
    """_read_yaml_dict returns an empty dict for missing or non-mapping YAML files."""
    assert _read_yaml_dict(tmp_path / "missing.yml") == {}
    list_yaml = tmp_path / "list.yml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")
    assert _read_yaml_dict(list_yaml) == {}


def test_get_app_paths_rejects_paths_outside_root() -> None:
    """get_app_paths raises ConfigurationError when configured paths escape ROOT, equal ROOT, or escape files_dir."""
    get_app_paths.cache_clear()
    try:
        for paths_override in (
            {"artifacts_dir": "../../outside"},
            {"files_dir": "."},
            {"persist_directory": "."},
            {"artifacts_dir": "../config"},
            {"artifacts_dir": "."},
        ):
            with patch("src.config.get_params", return_value={"paths": paths_override}):
                with pytest.raises(ConfigurationError, match="must resolve strictly within"):
                    get_app_paths()
    finally:
        get_app_paths.cache_clear()


def test_get_app_paths_rejects_empty_or_null_path() -> None:
    """get_app_paths raises ConfigurationError for empty or null-byte path entries."""
    get_app_paths.cache_clear()
    try:
        with patch("src.config.get_params", return_value={"paths": {"files_dir": "   "}}):
            with pytest.raises(ConfigurationError, match="empty or contain null"):
                get_app_paths()
        with patch("src.config.get_params", return_value={"paths": {"files_dir": None}}):
            with pytest.raises(ConfigurationError, match="non-empty string"):
                get_app_paths()
        with patch("src.config.get_params", return_value={"paths": ["bad"]}):
            with pytest.raises(ConfigurationError, match="mapping"):
                get_app_paths()
    finally:
        get_app_paths.cache_clear()
