# osprey

**osprey** is a Python 3.14+ Self-RAG pipeline that replaces single-shot
retrieval-then-generate chains with an adaptive LangGraph state machine,
hybrid ChromaDB + BM25 retrieval, DuckDuckGo web fallback, and iterative
hallucination and utility reflection loops.

## Features

- **3-way query routing**: `query_routing_node` classifies queries as `local_rag`, `web_search`, or `direct_generation` before touching the vector store.
- **Hybrid retrieval with RRF**: `HybridRetriever` fuses ChromaDB semantic search and BM25 keyword scoring via Reciprocal Rank Fusion.
- **Two-stage self-reflection**: `support_evaluation_node` checks factual grounding and `utility_assessment_node` checks answer completeness, retrying generation or query rewriting on failure.
- **Automatic web fallback**: Irrelevant local results route to `web_subgraph` using DuckDuckGo (`ddgs`) with retries.
- **OWASP LLM01 sandboxing and caching**: `_escape_xml_input` escapes dynamic inputs inside XML tags, and a thread-safe SQLite and TTL layer caches LLM responses.

## Failure modes and safeguards

| Failure Mode | Naive RAG | osprey Safeguard |
| :--- | :--- | :--- |
| **Unnecessary Retrieval** | Embeds every query, even simple greetings | `query_routing_node` routes directly to `direct_generation_node` |
| **Semantic Blind Spots** | Pure vector search misses exact IDs and terms | `HybridRetriever` blends ChromaDB + BM25 via RRF |
| **Stale or Missing Context** | Hallucinates when local PDFs lack the answer | `rag_retrieval_evaluation_node` falls back to `web_subgraph` |
| **Unsupported Claims** | Returns unverified LLM drafts to the user | `support_evaluation_node` and `utility_assessment_node` loop until grounded |
| **Prompt Injection** | Raw user/PDF text injected into system prompts | `_escape_xml_input` + XML tags (`<user_query>`, `<context>`) |

## Architecture

<!-- WORKFLOW_DIAGRAM_START -->
```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
  __start__([<p>__start__</p>]):::first
  query_routing(query_routing)
  rag_query_rewriting(rag_query_rewriting)
  rag_retrieval(rag_retrieval)
  rag_retrieval_evaluation(rag_retrieval_evaluation)
  support_evaluation(support_evaluation)
  direct_generation(direct_generation)
  grounded_generation(grounded_generation)
  utility_assessment(utility_assessment)
  __end__([<p>__end__</p>]):::last
  __start__ --> query_routing;
  grounded_generation --> support_evaluation;
  query_routing -. &nbsp;generate_directly&nbsp; .-> direct_generation;
  query_routing -. &nbsp;invoke_rag_retrieval&nbsp; .-> rag_query_rewriting;
  query_routing -. &nbsp;search_web&nbsp; .-> web_search\3a__start__;
  rag_query_rewriting --> rag_retrieval;
  rag_retrieval --> rag_retrieval_evaluation;
  rag_retrieval_evaluation -. &nbsp;generate_rag_response&nbsp; .-> grounded_generation;
  rag_retrieval_evaluation -. &nbsp;search_web&nbsp; .-> web_search\3a__start__;
  support_evaluation -. &nbsp;retry_generate_rag_response&nbsp; .-> grounded_generation;
  support_evaluation -. &nbsp;assess_utility&nbsp; .-> utility_assessment;
  utility_assessment -. &nbsp;end_workflow&nbsp; .-> __end__;
  utility_assessment -. &nbsp;retry_rag_query_rewriting&nbsp; .-> rag_query_rewriting;
  web_search\3a__end__ --> grounded_generation;
  direct_generation --> __end__;
  subgraph web_search
  web_search\3a__start__(<p>__start__</p>)
  web_search\3aweb_query_rewriting(web_query_rewriting)
  web_search\3aweb_search(web_search)
  web_search\3aweb_search_extraction(web_search_extraction)
  web_search\3a__end__(<p>__end__</p>)
  web_search\3a__start__ --> web_search\3aweb_query_rewriting;
  web_search\3aweb_query_rewriting --> web_search\3aweb_search;
  web_search\3aweb_search --> web_search\3aweb_search_extraction;
  web_search\3aweb_search_extraction -. &nbsp;end_workflow&nbsp; .-> web_search\3a__end__;
  web_search\3aweb_search_extraction -. &nbsp;retry_web_search&nbsp; .-> web_search\3aweb_query_rewriting;
  end
  classDef default fill:#f2f0ff,line-height:1.2
  classDef first fill-opacity:0
  classDef last fill:#bfb6fc
```
<!-- WORKFLOW_DIAGRAM_END -->

| Component | Technology | Role |
| :--- | :--- | :--- |
| Orchestration | LangGraph (`StateGraph`) | 3-way routing, retry loops, and subgraph execution |
| LLM and Embeddings | Google Gemini (`langchain-google-genai`) | Query routing, rewriting, generation, and self-evaluation |
| Hybrid Retrieval | ChromaDB + BM25 + RRF | Dense semantic + sparse keyword search with RRF fusion |
| Web Fallback | DuckDuckGo (`ddgs`) | Live web search subgraph when local RAG is insufficient |
| Validation and Caching | Pydantic v2 + SQLite | State schemas and TTL/SQLite LLM caching |

## Directory structure

```text
osprey/
├── config/
│   ├── params.yml           # Hyperparameters, paths, chunking, and retriever config
│   └── prompts.yml          # XML-sandboxed LLM prompts and instructions
├── files/
│   ├── artifacts/           # Generated runtime artifacts
│   ├── cache/               # Runtime cache files
│   ├── documents/           # Raw PDF source documents
│   └── workflows/           # Serialized workflow_viewer.pkl graph dump
├── notebooks/
│   └── print_workflow.ipynb # Interactive workflow graph visualization
├── src/
│   ├── core/
│   │   ├── graph.py         # StateGraph assembly, compilation and persistence
│   │   ├── nodes.py         # Routing, RAG, web, evaluation, and generation nodes
│   │   ├── rag.py           # RAGEngine: PDF/MD/TXT ingestion, chunking and ChromaDB
│   │   ├── retriever.py     # HybridRetriever (Chroma + BM25 + RRF)
│   │   ├── schema.py        # Pydantic State(BaseModel) and structured schemas
│   │   ├── tools.py         # DuckDuckGo web_search + TTL cache
│   │   └── web_graph.py     # Compiled web_subgraph with retry loop
│   ├── exception/           # Custom exception hierarchy and traceback formatting
│   ├── logger/              # Rotating file logger
│   ├── util/                # cache, display, helpers, pdf_cleaning, update_workflow_diagram
│   └── config.py            # AppPaths, get_params(), get_prompts()
├── tests/
│   ├── conftest.py          # Offline test isolation (telemetry, logging, mock keys)
│   ├── test_audit_fixes.py  # Audit fix regression tests
│   └── test_*.py            # Unit tests for core, cache, helpers, logger, main, pdf_cleaning, rag, web_graph
├── main.py                  # Driver script entry point
├── pyproject.toml           # Dependencies and ruff config
└── run_tests.sh             # Quality gates and test runner
```

## Getting started

```bash
# 1. Install dependencies
uv sync --all-extras --dev

# 2. Configure environment
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY (and optional LangSmith settings:
# LANGCHAIN_API_KEY, LANGCHAIN_TRACING_V2="true" or "false" to disable, LANGCHAIN_PROJECT="osprey")

# 3. Run a query
uv run python main.py --query "What documents are available?"

# 4. Run quality gates and tests
./run_tests.sh --no-sync
```

### Environment variables

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GOOGLE_API_KEY` | Yes | (none) | Google Gemini API key for LLM and embeddings |
| `LANGCHAIN_API_KEY` | No | (none) | LangSmith API key for tracing |
| `LANGCHAIN_TRACING_V2` | No | `"true"` | Enable LangSmith tracing (`"false"` to disable) |
| `LANGCHAIN_PROJECT` | No | `"osprey"` | LangSmith project name |

## Troubleshooting and FAQ

- **Missing or invalid `GOOGLE_API_KEY` at runtime**: Add a valid `GOOGLE_API_KEY` to `.env` in the repository root. Offline unit tests use mock keys from `tests/conftest.py`.
- **Empty local retrieval results**: Put `.pdf`, `.md`, or `.txt` files in `files/documents/` so `RAGEngine` indexes them into `chroma_store/`.
- **Web search timeouts or rate limits**: Adjust `web_search.timeout` in `config/params.yml`. Repeated queries use `TTLCache`.
- **Disable LangSmith tracing**: Set `LANGCHAIN_TRACING_V2="false"` in `.env`.
