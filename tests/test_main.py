import json
import logging
import os
import re
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pytest import MonkeyPatch

import main as main_module
from main import print_trace


def test_trace_explicit_path(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "files" / "artifacts"
    artifacts_dir.mkdir(parents=True)
    trace_file = artifacts_dir / "custom_trace.jsonl"
    trace_file.write_text(json.dumps({"scope": "main", "node": "start", "updates": {"ok": True}}) + "\n", encoding="utf-8")

    called_paths: list[Path] = []
    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(main_module, "print_trace", lambda path: called_paths.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace", str(trace_file)])

    main_module.main()

    assert called_paths == [trace_file.resolve()]


def test_trace_defaults_to_latest(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "files" / "artifacts"
    artifacts_dir.mkdir(parents=True)
    older_trace = artifacts_dir / "trace_20260101_000001.jsonl"
    latest_trace = artifacts_dir / "trace_20260101_000002.jsonl"
    older_trace.write_text("{}\n", encoding="utf-8")
    latest_trace.write_text("{}\n", encoding="utf-8")

    called_paths: list[Path] = []
    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(main_module, "print_trace", lambda path: called_paths.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace"])

    main_module.main()

    assert called_paths == [latest_trace.resolve()]


def test_trace_no_files_found(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "files" / "artifacts"
    artifacts_dir.mkdir(parents=True)

    called_paths: list[Path] = []
    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(main_module, "print_trace", lambda path: called_paths.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace"])

    main_module.main()

    assert called_paths == []


def test_trace_rejects_path_outside_artifacts(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    outside_file = tmp_path / "outside.jsonl"
    outside_file.write_text("{}\n", encoding="utf-8")
    artifacts_dir = tmp_path / "files" / "artifacts"
    artifacts_dir.mkdir(parents=True)

    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace", str(outside_file)])

    with pytest.raises(ValueError, match="Trace path must resolve within"):
        main_module.main()


def test_main_query_streams_workflow_and_writes_trace(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "custom_artifacts"
    printed_traces: list[Path] = []
    cache_calls: list[bool] = []
    close_calls: list[bool] = []

    def fake_stream(state: object, config: object, stream_mode: str, subgraphs: bool) -> list[tuple[tuple[str, ...], dict[str, object]]]:
        return [
            ((), {"query_routing": {"query_routing": "direct_generation"}}),
            ((), {"direct_generation": {"generated_response": "Mocked answer"}}),
        ]

    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(main_module, "configure_llm_cache", lambda: cache_calls.append(True))
    monkeypatch.setattr(main_module, "close_llm_cache", lambda: close_calls.append(True))
    monkeypatch.setattr(main_module.workflow, "stream", fake_stream)
    monkeypatch.setattr(main_module, "print_trace", lambda path: printed_traces.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "-q", "What is osprey?"])

    main_module.main()

    traces = list(artifacts_dir.glob("trace_*.jsonl"))
    assert cache_calls == [True]
    assert close_calls == [True]
    assert len(traces) == 1
    assert stat.S_IMODE(traces[0].stat().st_mode) == 0o600
    assert len(printed_traces) == 1
    assert printed_traces[0].resolve() == traces[0].resolve()
    lines = [json.loads(line) for line in traces[0].read_text(encoding="utf-8").splitlines()]
    assert [line["node"] for line in lines] == ["query_routing", "direct_generation"]


def test_trace_rejects_directory_path(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "files" / "artifacts"
    nested_dir = artifacts_dir / "subdir"
    nested_dir.mkdir(parents=True)

    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace", str(nested_dir)])

    with pytest.raises(FileNotFoundError, match="Trace file not found"):
        main_module.main()


def test_print_trace_renders_records_and_skips_malformed_lines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """print_trace formats valid scope/node/updates records and skips blank, malformed, or non-object lines."""
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        "\n"
        + json.dumps({"scope": "main", "node": "query_routing", "updates": {"query_routing": "local_rag"}})
        + "\n{bad-json\n[1, 2, 3]\n"
        + json.dumps({"scope": "web_search", "node": "web_search", "updates": {"web_search_results": "ok"}})
        + "\n",
        encoding="utf-8",
    )
    print_trace(trace_file)
    captured = re.sub(r"\x1b\[[0-9;]*m", "", capsys.readouterr().out)
    assert "query_routing" in captured
    assert "web_search" in captured
    assert "Skipping malformed trace line 3" in captured
    assert "Skipping non-object trace line 4" in captured


def test_trace_latest_skips_escaping_symlink_and_directory(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """--trace latest ignores directories and symlinks resolving outside artifacts_dirpath."""
    artifacts_dir = tmp_path / "files" / "artifacts"
    artifacts_dir.mkdir(parents=True)
    outside_file = tmp_path / "outside.jsonl"
    outside_file.write_text("{}\n", encoding="utf-8")
    valid_trace = artifacts_dir / "trace_20260101_000001.jsonl"
    valid_trace.write_text("{}\n", encoding="utf-8")
    (artifacts_dir / "trace_20260101_000002.jsonl").mkdir()
    (artifacts_dir / "trace_20260101_000003.jsonl").symlink_to(outside_file)
    loop_a = artifacts_dir / "trace_20260101_000004.jsonl"
    loop_b = artifacts_dir / "trace_20260101_000005.jsonl"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)

    called_paths: list[Path] = []
    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(main_module, "print_trace", lambda path: called_paths.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace"])

    main_module.main()

    assert called_paths == [valid_trace.resolve()]


def test_main_closes_llm_cache_on_stream_error(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    """close_llm_cache still runs when workflow.stream raises an exception."""
    artifacts_dir = tmp_path / "custom_artifacts"
    close_calls: list[bool] = []

    def failing_stream(state: object, config: object, stream_mode: str, subgraphs: bool) -> list[tuple[tuple[str, ...], dict[str, object]]]:
        raise RuntimeError("stream boom")

    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(main_module, "configure_llm_cache", lambda: None)
    monkeypatch.setattr(main_module, "close_llm_cache", lambda: close_calls.append(True))
    monkeypatch.setattr(main_module.workflow, "stream", failing_stream)
    monkeypatch.setattr(sys, "argv", ["main.py", "-q", "What is osprey?"])

    with pytest.raises(RuntimeError, match="stream boom"):
        main_module.main()

    assert close_calls == [True]


def test_main_trace_open_uses_nofollow_excl_closes_fd_and_redacts_chmod_log(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """main() opens traces with O_NOFOLLOW/O_EXCL, closes fd on fdopen failure, and redacts chmod errors."""
    artifacts_dir = tmp_path / "artifacts"
    observed_flags: list[int] = []
    closed_fds: list[int] = []
    real_open = os.open
    real_close = os.close

    def tracking_open(path: str | os.PathLike[str], flags: int, mode: int = 0o777) -> int:
        observed_flags.append(flags)
        return real_open(path, flags, mode)

    def failing_fdopen(fd: int, *args: object, **kwargs: object) -> object:
        raise RuntimeError("fdopen boom")

    def failing_fchmod(fd: int, mode: int) -> None:
        raise OSError("secret-chmod-detail")

    def tracking_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=artifacts_dir))
    monkeypatch.setattr(main_module, "configure_llm_cache", lambda: None)
    monkeypatch.setattr(main_module, "close_llm_cache", lambda: None)
    monkeypatch.setattr(main_module.os, "open", tracking_open)
    monkeypatch.setattr(main_module.os, "fchmod", failing_fchmod)
    monkeypatch.setattr(main_module.os, "fdopen", failing_fdopen)
    monkeypatch.setattr(main_module.os, "close", tracking_close)
    monkeypatch.setattr(sys, "argv", ["main.py", "-q", "What is osprey?"])

    with caplog.at_level(logging.WARNING), pytest.raises(RuntimeError, match="fdopen boom"):
        main_module.main()

    assert observed_flags
    assert observed_flags[0] & os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        assert observed_flags[0] & os.O_NOFOLLOW
    assert len(closed_fds) == 1
    assert "error_type=OSError" in caplog.text
    assert "secret-chmod-detail" not in caplog.text


def test_print_trace_and_paths_escape_rich_markup(
    tmp_path: Path,
    monkeypatch: MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """print_trace renders string updates with markup disabled and main escapes bracketed paths."""
    trace_file = tmp_path / "trace.jsonl"
    trace_file.write_text(
        json.dumps({"scope": "main", "node": "debug", "updates": "[bold red]fake[/bold red]"}) + "\n",
        encoding="utf-8",
    )
    print_trace(trace_file)
    captured_trace = capsys.readouterr().out
    assert "\x1b[1;31m" not in captured_trace
    assert "[bold red]fake[/bold red]" in re.sub(r"\x1b\[[0-9;]*m", "", captured_trace)

    bracketed_dir = tmp_path / "[red]artifacts[/red]"
    bracketed_dir.mkdir(parents=True)
    monkeypatch.setattr(main_module, "get_app_paths", lambda: SimpleNamespace(artifacts_dirpath=bracketed_dir))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace"])
    main_module.main()
    captured_empty = capsys.readouterr().out
    assert "[red]artifacts[/red]" in re.sub(r"\x1b\[[0-9;]*m|\n", "", captured_empty)
