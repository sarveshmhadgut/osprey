"""Evaluate retrieval accuracy across different `context_window` settings."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document

from src.core.rag import get_rag_engine
from src.core.retriever import HybridRetriever

DEFAULT_DATASET_PATH: Path = ROOT / "scripts" / "eval_dataset.json"

DEFAULT_EVAL_CASES: list[dict[str, Any]] = [
    {
        "query": "Compare Primary Lavender and Warm Butter Cream hex codes and usages",
        "expected_terms": ["#B5A3FF", "Primary Lavender", "#FFE6B0", "Warm Butter / Cream"],
    },
    {
        "query": "Warm Butter Cream strings warnings and Dim Greys Inactive terminal black",
        "expected_terms": ["#FFE6B0", "Warm Butter / Cream", "#8C8C8C", "Dim Greys / Inactive"],
    },
    {
        "query": "Pure Pitch Blacks canvas background and Deep Indigo Shadow comments",
        "expected_terms": ["#000000", "Pure Pitch Blacks", "#4b4188", "Deep Indigo / Shadow"],
    },
]


def _score_case(documents: list[Document], expected_terms: list[str]) -> tuple[bool, float, int]:
    combined_text: str = "\n".join(document.page_content for document in documents).lower()
    if not expected_terms:
        return True, 1.0, len(combined_text)
    matched: int = sum(1 for term in expected_terms if term.lower() in combined_text)
    recall: float = matched / len(expected_terms)
    return matched == len(expected_terms), recall, len(combined_text)


def evaluate_context_window(
    cases: list[dict[str, Any]],
    windows: list[int],
    k: int | None = None,
) -> dict[int, dict[str, float]]:
    """Run retrieval evaluation for each `context_window` value and return summary metrics."""
    if k is not None and (isinstance(k, bool) or not isinstance(k, int) or k < 1):
        raise ValueError(f"k must be a positive integer, got {k!r}.")
    rag_engine = get_rag_engine()
    base_retriever = rag_engine.get_retriever(k=k)
    if not isinstance(base_retriever, HybridRetriever):
        raise TypeError("Expected HybridRetriever when search_type is 'hybrid'.")

    results: dict[int, dict[str, float]] = {}
    for window in windows:
        if isinstance(window, bool) or not isinstance(window, int) or window < 0:
            raise ValueError(f"context_window must be a non-negative integer, got {window!r}.")
        retriever = base_retriever.model_copy(update={"context_window": window})
        hits: int = 0
        total_recall: float = 0.0
        total_chunks: int = 0
        total_chars: int = 0

        for case in cases:
            query: str = str(case.get("query", ""))
            raw_expected_terms: Any = case.get("expected_terms", [])
            if not isinstance(raw_expected_terms, list):
                raise ValueError(f"expected_terms must be a list for query {query!r}.")
            expected_terms: list[str] = [str(term) for term in raw_expected_terms]
            documents: list[Document] = retriever.invoke(query)
            is_hit, recall, char_count = _score_case(documents, expected_terms)
            hits += int(is_hit)
            total_recall += recall
            total_chunks += len(documents)
            total_chars += char_count

        count: int = max(len(cases), 1)
        results[window] = {
            "hit_rate": hits / count,
            "avg_term_recall": total_recall / count,
            "avg_chunks": total_chunks / count,
            "avg_chars": total_chars / count,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RAG retrieval accuracy across context_window settings.")
    parser.add_argument("--dataset", type=Path, default=None, help="Optional JSON file with [{query, expected_terms}].")
    parser.add_argument("--windows", type=int, nargs="+", default=[0, 1], help="context_window values to compare.")
    parser.add_argument("--k", type=int, default=None, help="Optional top-k override.")
    args = parser.parse_args()

    cases: list[dict[str, Any]] = DEFAULT_EVAL_CASES
    dataset_path: Path | None = args.dataset if args.dataset is not None else (DEFAULT_DATASET_PATH if DEFAULT_DATASET_PATH.is_file() else None)
    if dataset_path is not None:
        loaded_cases: Any = json.loads(dataset_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_cases, list) or not all(isinstance(item, dict) for item in loaded_cases):
            raise ValueError(f"Dataset file must contain a JSON array of objects: {dataset_path}")
        cases = loaded_cases

    metrics: dict[int, dict[str, float]] = evaluate_context_window(cases=cases, windows=args.windows, k=args.k)

    print(f"Evaluated {len(cases)} queries:")
    for window, summary in metrics.items():
        print(
            f"  context_window={window} | "
            f"hit_rate={summary['hit_rate']:.2%} | "
            f"avg_term_recall={summary['avg_term_recall']:.2%} | "
            f"avg_chunks={summary['avg_chunks']:.1f} | "
            f"avg_chars={summary['avg_chars']:.0f}"
        )


if __name__ == "__main__":
    main()


__all__: list[str] = [
    "DEFAULT_DATASET_PATH",
    "DEFAULT_EVAL_CASES",
    "evaluate_context_window",
    "main",
]
