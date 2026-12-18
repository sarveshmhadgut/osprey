"""
config.py: Centralized configuration, environment loading, and canonical repository paths.
"""

import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from src.exception import ConfigurationError, MyException
from src.logger import logging

ROOT: Path = Path(__file__).resolve().parents[1]
SUPPORTED_DOCUMENT_SUFFIXES: frozenset[str] = frozenset({".pdf", ".txt", ".md"})


@dataclass(frozen=True)
class AppPaths:
    """Immutable canonical directory and file paths for the osprey repository."""

    root: Path
    config_dir: Path
    params_file: Path
    prompts_file: Path
    files_dirpath: Path
    documents_dirpath: Path
    persist_dirpath: Path
    artifacts_dirpath: Path
    workflows_dirpath: Path


def _read_yaml_dict(filepath: Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary, returning {} if missing or invalid."""
    if not filepath.exists():
        return {}
    with open(filepath, encoding="utf-8") as yaml_file:
        data: Any = yaml.safe_load(yaml_file)
    return data if isinstance(data, dict) else {}


def _get_nested_value(data: Any, path: str | None, default: Any = None) -> Any:
    """Traverse a nested dict by '/' path segments, returning default if absent."""
    if path is None:
        return data
    current: Any = data
    for key in path.split("/"):
        if not isinstance(current, dict):
            return default
        current = current.get(key)
        if current is None:
            return default
    return current


@lru_cache(maxsize=1)
def _load_params() -> dict[str, Any]:
    """Load environment variables once and cache parsed params.yml configuration."""
    try:
        load_dotenv()
        params_filepath: Path = (ROOT / "config" / "params.yml").resolve()
        return _read_yaml_dict(params_filepath)
    except Exception as e:
        logging.error(f"Failed to load params configuration (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def get_params(path: str | None = None, default: Any = None) -> Any:
    """Return parsed params.yml configuration or a nested value by '/' path."""
    return _get_nested_value(_load_params(), path, default)


@lru_cache(maxsize=1)
def _load_prompts() -> dict[str, Any]:
    """Load and cache parsed prompts.yml configuration."""
    try:
        prompts_filepath: Path = (ROOT / "config" / "prompts.yml").resolve()
        return _read_yaml_dict(prompts_filepath)
    except Exception as e:
        logging.error(f"Failed to load prompts configuration (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


def get_prompts(path: str | None = None, default: Any = None) -> Any:
    """Return parsed prompts.yml configuration or a nested value by '/' path."""
    return _get_nested_value(_load_prompts(), path, default)


@lru_cache(maxsize=1)
def get_app_paths() -> AppPaths:
    """Resolve and return canonical repository paths from params.yml."""
    try:
        params: dict[str, Any] = get_params()
        raw_paths: Any = params.get("paths")
        if raw_paths is None:
            paths_config: dict[str, Any] = {}
        elif isinstance(raw_paths, dict):
            paths_config = raw_paths
        else:
            raise ConfigurationError("Configured 'paths' section must be a mapping.", sys)

        raw_files_dir: Any = paths_config["files_dir"] if "files_dir" in paths_config else "files"
        raw_persist_dir: Any = paths_config["persist_directory"] if "persist_directory" in paths_config else "chroma_store"
        raw_artifacts_dir: Any = paths_config["artifacts_dir"] if "artifacts_dir" in paths_config else "artifacts"

        validated_paths: dict[str, str] = {}
        for label, raw_value in (
            ("files_dir", raw_files_dir),
            ("persist_directory", raw_persist_dir),
            ("artifacts_dir", raw_artifacts_dir),
        ):
            if not isinstance(raw_value, str):
                raise ConfigurationError(f"Configured path '{label}' must be a non-empty string.", sys)
            stripped_value: str = raw_value.strip()
            if not stripped_value or "\x00" in stripped_value:
                raise ConfigurationError(f"Configured path '{label}' cannot be empty or contain null bytes.", sys)
            validated_paths[label] = stripped_value

        files_dirname: str = validated_paths["files_dir"]
        persist_dirname: str = validated_paths["persist_directory"]
        artifacts_dirname: str = validated_paths["artifacts_dir"]

        root_dirpath: Path = ROOT.resolve()
        config_dir: Path = (root_dirpath / "config").resolve()
        files_dir: Path = (root_dirpath / files_dirname).resolve()
        documents_dir: Path = (files_dir / "documents").resolve()
        persist_dir: Path = (root_dirpath / persist_dirname).resolve()
        artifacts_dir: Path = (files_dir / artifacts_dirname).resolve()
        workflows_dir: Path = (files_dir / "workflows").resolve()

        for label, resolved_path in (
            ("files_dir", files_dir),
            ("documents_dir", documents_dir),
            ("persist_directory", persist_dir),
            ("artifacts_dir", artifacts_dir),
            ("workflows_dir", workflows_dir),
        ):
            if resolved_path == root_dirpath or not resolved_path.is_relative_to(root_dirpath):
                raise ConfigurationError(f"Configured path '{label}' must resolve strictly within {root_dirpath}: {resolved_path}", sys)

        for label, resolved_path in (
            ("documents_dir", documents_dir),
            ("artifacts_dir", artifacts_dir),
            ("workflows_dir", workflows_dir),
        ):
            if resolved_path == files_dir or not resolved_path.is_relative_to(files_dir):
                raise ConfigurationError(f"Configured path '{label}' must resolve strictly within {files_dir}: {resolved_path}", sys)

        return AppPaths(
            root=root_dirpath,
            config_dir=config_dir,
            params_file=(config_dir / "params.yml").resolve(),
            prompts_file=(config_dir / "prompts.yml").resolve(),
            files_dirpath=files_dir,
            documents_dirpath=documents_dir,
            persist_dirpath=persist_dir,
            artifacts_dirpath=artifacts_dir,
            workflows_dirpath=workflows_dir,
        )
    except MyException:
        raise
    except Exception as e:
        logging.error(f"Failed to resolve application paths (error_type={type(e).__name__}).")
        raise MyException(e, sys) from e


__all__: list[str] = [
    "SUPPORTED_DOCUMENT_SUFFIXES",
    "AppPaths",
    "get_app_paths",
    "get_params",
    "get_prompts",
]
