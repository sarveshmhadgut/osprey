import argparse
import json
from datetime import datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig

from src.config import get_params
from src.core.graph import workflow
from src.core.schema import State
from src.util.display import console


def print_trace(trace_path: Path) -> None:
    """Pretty-print a saved JSONL workflow trace using Rich."""
    with trace_path.open("r", encoding="utf-8") as trace_file:
        for step_index, line in enumerate(trace_file, start=1):
            record = json.loads(line)
            scope = record.get("scope", "main")
            node = record.get("node", "unknown")
            updates = record.get("updates", {})
            console.rule(f"[bold cyan]step {step_index} | {scope} :: {node}[/]")
            console.print(updates)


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
        default="What are my VS Code settings color palette hex codes for dark onyx surfaces?",
        help="User query to run through the Self-RAG workflow.",
    )
    args = parser.parse_args()

    if args.trace is not None:
        if args.trace == "latest":
            artifacts_dir = Path("files/artifacts")
            traces = sorted(artifacts_dir.glob("trace_*.jsonl"))
            if not traces:
                console.print(f"[red]No trace files found in {artifacts_dir}[/]")
                return
            trace_path = traces[-1]
        else:
            artifacts_dir = Path("files/artifacts").resolve()
            trace_path = Path(args.trace).resolve()
            if not trace_path.is_relative_to(artifacts_dir):
                raise ValueError(f"Trace path must resolve within {artifacts_dir}")
        print_trace(trace_path)
        return

    config: RunnableConfig = {
        "run_name": "osprey-workflow",
        "recursion_limit": 50,
        "configurable": {
            "rag_k": get_params("retriever/k", 5),
            "rag_alpha": get_params("retriever/alpha", 0.5),
            "rag_rrf_k": get_params("retriever/rrf_k", 60),
            "rag_retrieval_max_retries": get_params("retries/rag_retrieval_max_retries", 2),
            "rag_query_rewriting_max_retries": get_params("retries/rag_query_rewriting_max_retries", 2),
            "web_search_max_retries": get_params("retries/web_search_max_retries", 2),
        },
    }

    artifacts_dir = Path("files/artifacts")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    trace_path = artifacts_dir / f"trace_{datetime.now():%Y%m%d_%H%M%S}.jsonl"

    final_state: dict[str, object] = {}

    with trace_path.open("w", encoding="utf-8") as trace_file:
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

    console.print(f"[green]Trace saved to {trace_path}[/]")
    print_trace(trace_path)
    console.rule("[bold green]Final State[/]")
    console.print(final_state)


if __name__ == "__main__":
    main()
