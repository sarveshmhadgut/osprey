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

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exception import MyException
from src.logger import logging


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
    with open(filepath, encoding="utf-8") as f:
        data: Any = yaml.safe_load(f)
    return data if isinstance(data, dict) else {}


@lru_cache(maxsize=1)
def _load_params() -> dict[str, Any]:
    """Load environment variables once and cache parsed params.yml configuration."""
    try:
        load_dotenv()
        params_filepath: Path = (ROOT / "config" / "params.yml").resolve()
        return _read_yaml_dict(params_filepath)
    except Exception as e:
        logging.info(f"Failed to load params configuration: {e}")
        raise MyException(e, sys) from e


def get_params(path: str | None = None, default: Any = None) -> Any:
    """Return parsed params.yml configuration or a nested value by '/' path."""
    data: Any = _load_params()
    if path is None:
        return data
    for key in path.split("/"):
        if not isinstance(data, dict):
            return default
        data = data.get(key)
        if data is None:
            return default
    return data


@lru_cache(maxsize=1)
def _load_prompts() -> dict[str, Any]:
    """Load and cache parsed prompts.yml configuration."""
    try:
        prompts_filepath: Path = (ROOT / "config" / "prompts.yml").resolve()
        return _read_yaml_dict(prompts_filepath)
    except Exception as e:
        logging.info(f"Failed to load prompts configuration: {e}")
        raise MyException(e, sys) from e


def get_prompts(path: str | None = None, default: Any = None) -> Any:
    """Return parsed prompts.yml configuration or a nested value by '/' path."""
    data: Any = _load_prompts()
    if path is None:
        return data
    for key in path.split("/"):
        if not isinstance(data, dict):
            return default
        data = data.get(key)
        if data is None:
            return default
    return data


@lru_cache(maxsize=1)
def get_app_paths() -> AppPaths:
    """Resolve and return canonical repository paths from params.yml."""
    try:
        params: dict[str, Any] = get_params()
        paths_config: dict[str, Any] = params.get("paths") or {}
        files_dirname: str = str(paths_config.get("files_dir", "files"))
        persist_dirname: str = str(paths_config.get("persist_directory", "chroma_store"))
        artifacts_dirname: str = str(paths_config.get("artifacts_dir", "artifacts"))

        config_dir: Path = (ROOT / "config").resolve()
        files_dir: Path = (ROOT / files_dirname).resolve()

        return AppPaths(
            root=ROOT,
            config_dir=config_dir,
            params_file=(config_dir / "params.yml").resolve(),
            prompts_file=(config_dir / "prompts.yml").resolve(),
            files_dirpath=files_dir,
            documents_dirpath=(files_dir / "documents").resolve(),
            persist_dirpath=(ROOT / persist_dirname).resolve(),
            artifacts_dirpath=(files_dir / artifacts_dirname).resolve(),
            workflows_dirpath=(files_dir / "workflows").resolve(),
        )
    except Exception as e:
        logging.info(f"Failed to resolve application paths: {e}")
        raise MyException(e, sys) from e


__all__: list[str] = [
    "AppPaths",
    "get_app_paths",
    "get_params",
    "get_prompts",
]
