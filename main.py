import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from rich.markup import escape

from src.config import get_app_paths, get_params
from src.core.graph import workflow
from src.core.schema import State
from src.logger import config_logger, logging
from src.util.cache import close_llm_cache, configure_llm_cache
from src.util.display import console


def print_trace(trace_path: Path) -> None:
    """Pretty-print a saved JSONL workflow trace using Rich."""
    with trace_path.open("r", encoding="utf-8") as trace_file:
        for step_index, line in enumerate(trace_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as decode_error:
                console.print(f"[yellow]Skipping malformed trace line {step_index}: {escape(str(decode_error))}[/]")
                continue
            if not isinstance(record, dict):
                console.print(f"[yellow]Skipping non-object trace line {step_index}[/]")
                continue
            scope = record.get("scope", "main")
            node = record.get("node", "unknown")
            updates = record.get("updates", {})
            console.rule(f"[bold cyan]step {step_index} | {escape(str(scope))} :: {escape(str(node))}[/]")
            console.print(updates, markup=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Self-RAG workflow or inspect a saved trace.")
    parser.add_argument(
        "--trace",
        nargs="?",
        const="latest",
        help="Path to a saved .jsonl trace file to pretty-print (defaults to latest in files/artifacts).",
    )
    parser.add_argument(
        "-q",
        "--query",
        default="Summarize the key topics covered in the local documents.",
        help="User query to run through the Self-RAG workflow.",
    )
    args = parser.parse_args()

    if args.trace is not None:
        artifacts_dir = get_app_paths().artifacts_dirpath.resolve()
        if args.trace == "latest":
            traces: list[Path] = []
            for candidate in sorted(artifacts_dir.glob("trace_*.jsonl")):
                try:
                    resolved_candidate: Path = candidate.resolve()
                except OSError, RuntimeError:
                    continue
                if resolved_candidate.is_relative_to(artifacts_dir) and resolved_candidate.is_file():
                    traces.append(resolved_candidate)
            if not traces:
                console.print(f"[red]No trace files found in {escape(str(artifacts_dir))}[/]")
                return
            trace_path = traces[-1]
        else:
            trace_path = Path(args.trace).resolve()
            if not trace_path.is_relative_to(artifacts_dir):
                raise ValueError(f"Trace path must resolve within {artifacts_dir}")
            if not trace_path.is_file():
                raise FileNotFoundError(f"Trace file not found: {trace_path}")
        print_trace(trace_path)
        return

    config_logger()
    configure_llm_cache()

    config: RunnableConfig = {
        "run_name": "osprey-workflow",
        "recursion_limit": 50,
        "configurable": {
            "rag_k": get_params("retriever/k", 5),
            "rag_alpha": get_params("retriever/alpha", 0.5),
            "rag_rrf_k": get_params("retriever/rrf_k", 60),
            "rag_retrieval_max_retries": get_params("retries/rag_retrieval_max_retries", 1),
            "rag_query_rewriting_max_retries": get_params("retries/rag_query_rewriting_max_retries", 1),
            "web_search_max_retries": get_params("retries/web_search_max_retries", 1),
        },
    }

    artifacts_dir = get_app_paths().artifacts_dirpath
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    trace_path = artifacts_dir / f"trace_{datetime.now(UTC):%Y%m%d_%H%M%S_%f}_{uuid4().hex[:6]}.jsonl"

    final_state: dict[str, object] = {}

    try:
        open_flags: int = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        file_descriptor: int = os.open(trace_path, open_flags, 0o600)
        try:
            try:
                if hasattr(os, "fchmod"):
                    os.fchmod(file_descriptor, 0o600)
                else:
                    os.chmod(trace_path, 0o600)
            except OSError as chmod_error:
                logging.warning(f"Could not restrict trace file permissions (error_type={type(chmod_error).__name__}).")
            trace_file = os.fdopen(file_descriptor, "w", encoding="utf-8")
        except Exception:
            os.close(file_descriptor)
            raise
        with trace_file:
            for namespace, update in workflow.stream(
                State(user_query=args.query),
                config=config,
                stream_mode="updates",
                subgraphs=True,
            ):
                if not isinstance(update, dict):
                    continue
                scope = " -> ".join(namespace) if namespace else "main"
                for node_name, payload in update.items():
                    if not namespace and isinstance(payload, dict):
                        final_state.update(payload)
                    record = {"scope": scope, "node": node_name, "updates": payload}
                    trace_file.write(json.dumps(record, default=str) + "\n")
                    trace_file.flush()
    finally:
        close_llm_cache()

    console.print(f"[green]Trace saved to {escape(str(trace_path))}[/]")
    print_trace(trace_path)
    console.rule("[bold green]Final State[/]")
    console.print(final_state)


if __name__ == "__main__":
    main()


__all__: list[str] = [
    "main",
    "print_trace",
]
