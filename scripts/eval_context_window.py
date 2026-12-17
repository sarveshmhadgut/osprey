"""Evaluate retrieval accuracy across different `context_window` settings."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT: Path = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.documents import Document  # noqa: E402

from src.core.rag import get_rag_engine  # noqa: E402
from src.core.retriever import HybridRetriever  # noqa: E402

DEFAULT_EVAL_CASES: list[dict[str, Any]] = [
    {
        "query": "VS Code settings color palette hex codes for dark onyx surfaces",
        "expected_terms": ["#0B0B12", "#11111a", "#11111B", "#0B0B1277"],
    },
    {
        "query": "Primary Lavender signature UI accent hex code and usages",
        "expected_terms": ["#B5A3FF", "Signature UI Accent", "focus rings"],
    },
    {
        "query": "Mint Seafoam Cyan classes types interfaces git additions",
        "expected_terms": ["#80FFEA", "Classes", "git additions"],
    },
]


def _score_case(documents: list[Document], expected_terms: list[str]) -> tuple[bool, float, int]:
    combined_text: str = "\n".join(doc.page_content for doc in documents).lower()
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
    rag_engine = get_rag_engine()
    base_retriever = rag_engine.get_retriever(k=k)
    if not isinstance(base_retriever, HybridRetriever):
        raise TypeError("Expected HybridRetriever when search_type is 'hybrid'.")

    results: dict[int, dict[str, float]] = {}
    for window in windows:
        retriever = base_retriever.model_copy(update={"context_window": window})
        hits: int = 0
        total_recall: float = 0.0
        total_chunks: int = 0
        total_chars: int = 0

        for case in cases:
            query: str = str(case["query"])
            expected_terms: list[str] = [str(term) for term in case.get("expected_terms", [])]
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
    if args.dataset is not None:
        cases = json.loads(args.dataset.read_text(encoding="utf-8"))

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
