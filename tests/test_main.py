import json
import sys
from pathlib import Path

from pytest import MonkeyPatch

import main as main_module


def test_trace_explicit_path(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "files" / "artifacts"
    artifacts_dir.mkdir(parents=True)
    trace_file = artifacts_dir / "custom_trace.jsonl"
    trace_file.write_text(json.dumps({"scope": "main", "node": "start", "updates": {"ok": True}}) + "\n", encoding="utf-8")

    called_paths: list[Path] = []
    monkeypatch.chdir(tmp_path)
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
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main_module, "print_trace", lambda path: called_paths.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace"])

    main_module.main()

    assert called_paths == [Path("files/artifacts/trace_20260101_000002.jsonl")]


def test_trace_no_files_found(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    artifacts_dir = tmp_path / "files" / "artifacts"
    artifacts_dir.mkdir(parents=True)

    called_paths: list[Path] = []
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main_module, "print_trace", lambda path: called_paths.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace"])

    main_module.main()

    assert called_paths == []


def test_trace_rejects_path_outside_artifacts(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    outside_file = tmp_path / "outside.jsonl"
    outside_file.write_text("{}\n", encoding="utf-8")
    (tmp_path / "files" / "artifacts").mkdir(parents=True)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["main.py", "--trace", str(outside_file)])

    try:
        main_module.main()
    except ValueError as exc:
        assert "Trace path must resolve within" in str(exc)
    else:
        raise AssertionError("Expected ValueError for trace path outside files/artifacts")


def test_main_query_streams_workflow_and_writes_trace(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    printed_traces: list[Path] = []

    def fake_stream(state: object, config: object, stream_mode: str, subgraphs: bool) -> list[tuple[tuple[str, ...], dict[str, object]]]:
        return [
            ((), {"query_routing": {"query_routing": "direct_generation"}}),
            ((), {"direct_generation": {"generated_response": "Mocked answer"}}),
        ]

    monkeypatch.setattr(main_module.workflow, "stream", fake_stream)
    monkeypatch.setattr(main_module, "print_trace", lambda path: printed_traces.append(path))
    monkeypatch.setattr(sys, "argv", ["main.py", "-q", "What is osprey?"])

    main_module.main()

    traces = list((tmp_path / "files" / "artifacts").glob("trace_*.jsonl"))
    assert len(traces) == 1
    assert len(printed_traces) == 1
    assert printed_traces[0].resolve() == traces[0].resolve()
    lines = [json.loads(line) for line in traces[0].read_text(encoding="utf-8").splitlines()]
    assert [line["node"] for line in lines] == ["query_routing", "direct_generation"]
