"""Unit tests for scripts.clean_local_artifacts."""

from pathlib import Path
from unittest.mock import patch

import pytest

from scripts.clean_local_artifacts import _display_label, collect_cleanup_targets, main, remove_targets
from src.config import AppPaths


def _build_app_paths(tmp_path: Path) -> AppPaths:
    root_dirpath = tmp_path / "repo"
    config_dirpath = root_dirpath / "config"
    files_dirpath = root_dirpath / "files"
    documents_dirpath = files_dirpath / "documents"
    persist_dirpath = root_dirpath / "chroma_store"
    artifacts_dirpath = files_dirpath / "artifacts"
    workflows_dirpath = files_dirpath / "workflows"
    for directory in (root_dirpath / "logs", config_dirpath, documents_dirpath, persist_dirpath, artifacts_dirpath, workflows_dirpath):
        directory.mkdir(parents=True)
    return AppPaths(
        root=root_dirpath,
        config_dir=config_dirpath,
        params_file=config_dirpath / "params.yml",
        prompts_file=config_dirpath / "prompts.yml",
        files_dirpath=files_dirpath,
        documents_dirpath=documents_dirpath,
        persist_dirpath=persist_dirpath,
        artifacts_dirpath=artifacts_dirpath,
        workflows_dirpath=workflows_dirpath,
    )


def test_clean_local_artifacts_dry_run_preserves_all_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Default invocation previews targets without deleting anything or touching protected files."""
    app_paths = _build_app_paths(tmp_path)
    log_file = app_paths.root / "logs" / "osprey.log"
    log_file.write_text("log data", encoding="utf-8")
    trace_file = app_paths.artifacts_dirpath / "trace_001.jsonl"
    trace_file.write_text("{}\n", encoding="utf-8")
    pickle_file = app_paths.workflows_dirpath / "workflow_viewer.pkl"
    pickle_file.write_bytes(b"pkl")
    chroma_file = app_paths.persist_dirpath / "chroma.sqlite3"
    chroma_file.write_bytes(b"db")
    env_file = app_paths.root / ".env"
    env_file.write_text("SECRET=placeholder\n", encoding="utf-8")
    document_file = app_paths.documents_dirpath / "guide.pdf"
    document_file.write_bytes(b"pdf")
    (app_paths.artifacts_dirpath / ".gitkeep").write_text("", encoding="utf-8")

    with patch("scripts.clean_local_artifacts.get_app_paths", return_value=app_paths):
        exit_code = main([])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "DRY RUN: 3 target(s)" in output
    assert log_file.exists()
    assert trace_file.exists()
    assert pickle_file.exists()
    assert chroma_file.exists()
    assert env_file.exists()
    assert document_file.exists()


def test_clean_local_artifacts_apply_and_opt_in_flags(tmp_path: Path) -> None:
    """--apply removes default targets plus opt-in chroma and scratch entries while sparing protected files."""
    app_paths = _build_app_paths(tmp_path)
    log_file = app_paths.root / "logs" / "run.log"
    log_file.write_text("log", encoding="utf-8")
    trace_file = app_paths.artifacts_dirpath / "trace_002.jsonl"
    trace_file.write_text("{}\n", encoding="utf-8")
    gitkeep_artifacts = app_paths.artifacts_dirpath / ".gitkeep"
    gitkeep_artifacts.write_text("", encoding="utf-8")
    pickle_file = app_paths.workflows_dirpath / "workflow_viewer.pkl"
    pickle_file.write_bytes(b"pkl")
    gitkeep_workflows = app_paths.workflows_dirpath / ".gitkeep"
    gitkeep_workflows.write_text("", encoding="utf-8")
    document_file = app_paths.documents_dirpath / "notes.md"
    document_file.write_text("keep", encoding="utf-8")
    env_file = app_paths.root / ".env"
    env_file.write_text("KEY=value\n", encoding="utf-8")
    env_in_logs = app_paths.root / "logs" / ".env.log"
    env_in_logs.write_text("LOG_SECRET=1\n", encoding="utf-8")
    env_in_artifacts = app_paths.artifacts_dirpath / ".env.jsonl"
    env_in_artifacts.write_text("TRACE_SECRET=1\n", encoding="utf-8")
    chroma_env = app_paths.persist_dirpath / ".env"
    chroma_env.write_text("DB_SECRET=1\n", encoding="utf-8")
    chroma_env_local = app_paths.persist_dirpath / ".env.local"
    chroma_env_local.write_text("DB_LOCAL_SECRET=1\n", encoding="utf-8")
    chroma_sqlite = app_paths.persist_dirpath / "chroma.sqlite3"
    chroma_sqlite.write_bytes(b"sqlite")
    chroma_subdir = app_paths.persist_dirpath / "collection-uuid"
    chroma_subdir.mkdir()
    (chroma_subdir / "index.bin").write_bytes(b"bin")

    scratch_dir = tmp_path / "external_scratch"
    scratch_dir.mkdir()
    scratch_txt = scratch_dir / "audit_requirements.txt"
    scratch_txt.write_text("pkg==1.0\n", encoding="utf-8")
    scratch_env = scratch_dir / ".env.txt"
    scratch_env.write_text("SCRATCH_SECRET=1\n", encoding="utf-8")
    scratch_keep = scratch_dir / "notes.md"
    scratch_keep.write_text("keep", encoding="utf-8")

    collected = collect_cleanup_targets(app_paths=app_paths, include_chroma=True, scratch_dir=scratch_dir)
    for protected in (env_in_logs, env_in_artifacts, chroma_env, chroma_env_local, scratch_env):
        assert protected not in collected

    with patch("scripts.clean_local_artifacts.get_app_paths", return_value=app_paths):
        exit_code = main(["--apply", "--include-chroma", "--scratch-dir", str(scratch_dir)])

    assert exit_code == 0
    assert not log_file.exists()
    assert not trace_file.exists()
    assert not pickle_file.exists()
    assert not chroma_sqlite.exists()
    assert not chroma_subdir.exists()
    assert app_paths.persist_dirpath.exists()
    assert not scratch_txt.exists()
    assert scratch_keep.exists()
    assert gitkeep_artifacts.exists()
    assert gitkeep_workflows.exists()
    assert document_file.exists()
    assert env_file.exists()
    for protected in (env_in_logs, env_in_artifacts, chroma_env, chroma_env_local, scratch_env):
        assert protected.exists()


def test_clean_local_artifacts_skips_symlinks_and_rejects_invalid_scratch(tmp_path: Path) -> None:
    """Escaping symlinks are never collected, and invalid scratch directories fail cleanly."""
    app_paths = _build_app_paths(tmp_path)
    outside_log = tmp_path / "outside.log"
    outside_log.write_text("outside", encoding="utf-8")
    (app_paths.root / "logs" / "escape.log").symlink_to(outside_log)
    outside_trace = tmp_path / "outside.jsonl"
    outside_trace.write_text("{}\n", encoding="utf-8")
    (app_paths.artifacts_dirpath / "escape.jsonl").symlink_to(outside_trace)
    outside_pickle = tmp_path / "outside.pkl"
    outside_pickle.write_bytes(b"outside")
    (app_paths.workflows_dirpath / "workflow_viewer.pkl").symlink_to(outside_pickle)
    outside_chroma = tmp_path / "outside_dir"
    outside_chroma.mkdir()
    (app_paths.persist_dirpath / "escape_dir").symlink_to(outside_chroma)

    targets = collect_cleanup_targets(app_paths=app_paths, include_chroma=True)
    assert targets == []

    with pytest.raises(ValueError, match="does not exist") as missing_error:
        collect_cleanup_targets(app_paths=app_paths, scratch_dir=tmp_path / "missing-secret-name")
    assert "missing-secret-name" not in str(missing_error.value)
    with pytest.raises(ValueError, match="outside the repository root"):
        collect_cleanup_targets(app_paths=app_paths, scratch_dir=app_paths.root)
    with pytest.raises(ValueError, match="outside the repository root"):
        collect_cleanup_targets(app_paths=app_paths, scratch_dir=app_paths.config_dir)
    with pytest.raises(ValueError, match="outside the repository root"):
        collect_cleanup_targets(app_paths=app_paths, scratch_dir=app_paths.documents_dirpath)
    with pytest.raises(ValueError, match="ancestor of the repository root"):
        collect_cleanup_targets(app_paths=app_paths, scratch_dir=app_paths.root.parent)
    with patch("scripts.clean_local_artifacts.get_app_paths", return_value=app_paths):
        assert main(["--scratch-dir", str(app_paths.root)]) == 1


def test_clean_local_artifacts_blocks_symlinked_logs_dir_scratch_loops_and_redacts_errors(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Symlinked logs/, symlinked/looping scratch dirs, and deletion OSError details are safely handled."""
    app_paths = _build_app_paths(tmp_path)
    external_logs = tmp_path / "external_logs"
    external_logs.mkdir()
    external_log = external_logs / "keep.log"
    external_log.write_text("keep", encoding="utf-8")
    logs_dir = app_paths.root / "logs"
    logs_dir.rmdir()
    logs_dir.symlink_to(external_logs)

    assert collect_cleanup_targets(app_paths=app_paths) == []
    assert external_log.exists()

    scratch_link = tmp_path / "scratch_link"
    scratch_link.symlink_to(external_logs)
    with pytest.raises(ValueError, match="symlink"):
        collect_cleanup_targets(app_paths=app_paths, scratch_dir=scratch_link)

    real_resolve = Path.resolve

    def _fail_on_scratch(path_obj: Path, strict: bool = False) -> Path:
        if path_obj == external_logs:
            raise RuntimeError("loop-secret")
        return real_resolve(path_obj, strict=strict)

    with patch("scripts.clean_local_artifacts.Path.resolve", autospec=True, side_effect=_fail_on_scratch):
        with patch("scripts.clean_local_artifacts.get_app_paths", return_value=app_paths):
            assert main(["--scratch-dir", str(external_logs)]) == 1
        stderr_loop = capsys.readouterr().err
        assert _display_label(external_logs, app_paths.root) == str(external_logs)
    assert "error_type=RuntimeError" in stderr_loop
    assert "loop-secret" not in stderr_loop

    failing_file = tmp_path / "locked.log"
    failing_file.write_text("locked", encoding="utf-8")
    with patch("scripts.clean_local_artifacts.Path.unlink", side_effect=OSError("secret-delete-detail")):
        removed_count, failed_count = remove_targets([failing_file])
    stderr_delete = capsys.readouterr().err
    assert (removed_count, failed_count) == (0, 1)
    assert "error_type=OSError" in stderr_delete
    assert "secret-delete-detail" not in stderr_delete
