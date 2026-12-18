# osprey

**osprey** replaces single-shot retrieval-then-generate chains with an adaptive
LangGraph Self-RAG state machine. Instead of blindly embedding every prompt and
returning unverified drafts, it routes queries across local hybrid retrieval,
live web fallback, and direct generation. It then iterates through factual
grounding and utility reflection loops before returning an answer.

## Table of Contents

- [What Makes It Interesting](#what-makes-it-interesting)
- [The Problem: Why Architecture Matters](#the-problem-why-architecture-matters)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture Deep Dive](#architecture-deep-dive)
  - [High-Level System Architecture](#high-level-system-architecture)
  - [LangGraph Workflow and State Machine](#langgraph-workflow-and-state-machine)
  - [State Schema](#state-schema)
  - [Node and Tool Ecosystem](#node-and-tool-ecosystem)
- [How It Works](#how-it-works)
- [Configuration Reference](#configuration-reference)
- [Directory Structure](#directory-structure)
- [Getting Started](#getting-started)
- [Troubleshooting and FAQ](#troubleshooting-and-faq)

## What Makes It Interesting

- **3-way adaptive routing**: `query_routing_node` inspects available local documents and routes queries to `local_rag`, `web_search`, or `direct_generation` before touching ChromaDB.
- **Hybrid retrieval with neighbor context**: `HybridRetriever` fuses dense ChromaDB search with sparse BM25 lexical scoring via weighted Reciprocal Rank Fusion (RRF), then expands hits with neighboring chunks from the same document.
- **Dedicated web fallback subgraph**: Off-topic or missing local documents route to `web_subgraph`, which rewrites queries, searches DuckDuckGo (`ddgs`), extracts relevant facts, and retries up to `web_search_max_retries`.
- **Two-stage self-reflection**: `support_evaluation_node` checks factual grounding against retrieved RAG and web context, and `utility_assessment_node` verifies the answer directly addresses the query.
- **Defense-in-depth and caching**: `_escape_xml_input` neutralizes untrusted XML delimiters, repository path guards contain ingestion/cache/trace operations inside `ROOT`, and a thread-safe SQLite/memory/TTL layer caches LLM and search calls.

## The Problem: Why Architecture Matters

| Failure Mode | Naive RAG | osprey Safeguard |
| :--- | :--- | :--- |
| **Unnecessary Retrieval** | Embeds every query, even timeless general questions | `query_routing_node` routes directly to `direct_generation_node` |
| **Semantic Blind Spots** | Pure vector search misses exact IDs and keywords | `HybridRetriever` blends ChromaDB + BM25 via weighted RRF |
| **Stale or Missing Context** | Hallucinates when local PDFs lack the answer | `rag_retrieval_evaluation_node` falls back to `web_subgraph` |
| **Unsupported Claims** | Returns unverified LLM drafts directly to users | `support_evaluation_node` and `utility_assessment_node` loop until grounded |
| **Prompt Injection** | Raw user or document text breaks prompt boundaries | `_escape_xml_input` + passive-data directives across XML tags (`<user_query>`, `<available_documents>`, `<retrieved_documents>`, `<web_search_results>`, `<support_status>`, `<support_evidence>`, `<document>`, `<generated_answer>`, `<retrieved_context>`, `<previous_query>`, `<web_search_context>`) |

## Features

- **3-way query routing**: Classifies incoming queries as `local_rag`, `web_search`, or `direct_generation`.
- **Hybrid retrieval with RRF**: Combines ChromaDB dense retrieval and BM25 lexical matching with configurable `alpha`, `rrf_k`, and `context_window`.
- **Automatic web fallback**: Routes insufficient local retrieval to `web_subgraph` backed by DuckDuckGo (`ddgs`) with retry logic and transient network handling.
- **Two-stage reflection loops**: Retries generation on unsupported claims and rewrites local RAG queries when utility is `not_useful`.
- **OWASP LLM01 sandboxing and caching**: Escapes dynamic inputs in XML context tags and caches LLM (`InMemoryCache` or `SQLiteLLMCache`) and web search (`TTLCache`) responses.

## Tech Stack

| Component | Technology | Role |
| :--- | :--- | :--- |
| **Orchestration** | LangGraph (`StateGraph`) | 3-way routing, reflection retry loops, and `web_subgraph` execution |
| **LLM and Embeddings** | Google Gemini (`langchain-google-genai`) | Routing, rewriting, generation, embeddings, and self-evaluation |
| **Hybrid Retrieval** | ChromaDB + BM25 + RRF (`langchain-chroma`, `rank-bm25`) | Dense semantic and sparse keyword search with RRF fusion |
| **Document Parsing** | PyMuPDF (`pymupdf`) | PDF text extraction with ligature and layout cleaning |
| **Web Fallback** | DuckDuckGo (`ddgs`) | Live web search fallback when local RAG is insufficient |
| **Validation and CLI** | Pydantic v2, Rich | Typed workflow state, structured outputs, and JSONL trace rendering |
| **Observability** | LangSmith, rotating logs | Optional workflow tracing and rotating `logs/osprey.log` |
| **Tooling** | `uv`, Ruff, Mypy, Pytest | Dependency locking, lint/security checks, strict typing, and offline tests |

## Architecture Deep Dive

### High-Level System Architecture

```mermaid
graph TD
    subgraph CLI ["CLI and Trace Layer"]
        USER["User Query CLI<br/>(main.py)"]
        TRACE["JSONL Trace Viewer<br/>(files/artifacts/)"]
    end

    subgraph ENGINE ["LangGraph Self-RAG Core (src/core/)"]
        GRAPH["Main StateGraph<br/>(graph.py)"]
        EVAL["Grounding and Utility<br/>(nodes.py + routing.py)"]
    end

    subgraph STORAGE ["Vector Store and Cache"]
        CHROMA[("ChromaDB + BM25<br/>(chroma_store/)")]
        CACHE[("LLM and TTL Cache<br/>(src/util/cache.py)")]
    end

    subgraph WEB ["Web Fallback Subgraph (web_graph.py)"]
        DDG["DuckDuckGo Search<br/>(src/core/tools.py)"]
    end

    subgraph TELEMETRY ["Observability"]
        LANGSMITH["LangSmith Tracing<br/>(LANGCHAIN_TRACING_V2)"]
    end

    USER --> GRAPH
    GRAPH <--> CHROMA
    GRAPH --> EVAL
    EVAL -->|"Insufficient local context"| DDG
    DDG --> EVAL
    EVAL --> TRACE
    GRAPH <--> CACHE
    GRAPH -.-> LANGSMITH

    style CLI fill:#000000,stroke:#7CD6FF,color:#7CD6FF
    style ENGINE fill:#000000,stroke:#B5A3FF,color:#B5A3FF
    style STORAGE fill:#000000,stroke:#80FFEA,color:#80FFEA
    style WEB fill:#000000,stroke:#FDE6B0,color:#FDE6B0
    style TELEMETRY fill:#000000,stroke:#FFA2B8,color:#FFA2B8

    classDef clientNode fill:#7CD6FF22,stroke:#7CD6FF,color:#E0E8FF
    classDef orchNode fill:#B5A3FF22,stroke:#B5A3FF,color:#E0E8FF
    classDef storageNode fill:#80FFEA22,stroke:#80FFEA,color:#E0E8FF
    classDef toolNode fill:#FDE6B022,stroke:#FDE6B0,color:#E0E8FF
    classDef teleNode fill:#FEB2D922,stroke:#FEB2D9,color:#E0E8FF

    class USER,TRACE clientNode
    class GRAPH,EVAL orchNode
    class CHROMA,CACHE storageNode
    class DDG toolNode
    class LANGSMITH teleNode

    linkStyle default stroke:#aaaaaa,stroke-width:1px
```

### LangGraph Workflow and State Machine

<!-- WORKFLOW_DIAGRAM_START -->
```mermaid
---
config:
  flowchart:
    curve: linear
    htmlLabels: false
  look: classic
  theme: base
  themeVariables:
    background: '#000000'
    clusterBkg: '#1C1914'
    clusterBorder: '#A19787'
    darkMode: true
    edgeLabelBackground: '#0C0814'
    fontFamily: Satoshi, arial, helvetica, sans-serif
    fontSize: 11px
    lineColor: '#B5A3FF'
    primaryBorderColor: '#B5A3FF'
    primaryColor: '#221834'
    primaryTextColor: '#E0E8FF'
    tertiaryColor: '#0C0814'
    tertiaryTextColor: '#E0E8FF'
    textColor: '#E0E8FF'
    titleColor: '#E0E8FF'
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
  query_routing -.  generate_directly  .-> direct_generation;
  query_routing -.  invoke_rag_retrieval  .-> rag_query_rewriting;
  query_routing -.  search_web  .-> web_search\3a__start__;
  rag_query_rewriting --> rag_retrieval;
  rag_retrieval --> rag_retrieval_evaluation;
  rag_retrieval_evaluation -.  generate_rag_response  .-> grounded_generation;
  rag_retrieval_evaluation -.  search_web  .-> web_search\3a__start__;
  support_evaluation -.  retry_generate_rag_response  .-> grounded_generation;
  support_evaluation -.  assess_utility  .-> utility_assessment;
  utility_assessment -.  complete_workflow  .-> __end__;
  utility_assessment -.  retry_rag_query_rewriting  .-> rag_query_rewriting;
  web_search\3a__end__ --> grounded_generation;
  direct_generation --> __end__;
  subgraph web_search
  web_search\3a__start__([<p>__start__</p>]):::first
  web_search\3aweb_query_rewriting(web_query_rewriting)
  web_search\3aweb_search(web_search)
  web_search\3aweb_search_extraction(web_search_extraction)
  web_search\3a__end__([<p>__end__</p>]):::last
  web_search\3a__start__ --> web_search\3aweb_query_rewriting;
  web_search\3aweb_query_rewriting --> web_search\3aweb_search;
  web_search\3aweb_search --> web_search\3aweb_search_extraction;
  web_search\3aweb_search_extraction -.  exit_web_search  .-> web_search\3a__end__;
  web_search\3aweb_search_extraction -.  retry_web_search  .-> web_search\3aweb_query_rewriting;
  end
  classDef default fill:#221834,stroke:#B5A3FF,color:#E0E8FF,font-weight:bold,rx:8px,ry:8px
  classDef first fill:#AF87FF,stroke:#140e20,color:#140e20,font-weight:bold,rx:8px,ry:8px
  classDef last fill:#AF87FF,stroke:#140e20,color:#140e20,font-weight:bold,rx:8px,ry:8px
```
<!-- WORKFLOW_DIAGRAM_END -->

### State Schema

`State` (Pydantic `BaseModel`) in `src/core/schema.py` holds workflow state:

| Field | Type | Default | Purpose |
| :--- | :--- | :--- | :--- |
| `user_query` | `str` (`1..2000` chars) | (required) | Original user query |
| `query_routing` | `"local_rag" \| "web_search" \| "direct_generation"` | `"direct_generation"` | Initial router decision |
| `rewritten_rag_query` | `str` | `""` | Hybrid-retrieval-optimized query |
| `rag_query_rewriting_current_retries` | `int` (`>=0`) | `0` | RAG rewrite retry counter |
| `retrieved_rag_documents` | `list[Document]` | `[]` | Retrieved and filtered local chunks |
| `rag_retrieval_relevance` | `bool` | `False` | Topic-level relevance gate result |
| `rewritten_web_query` | `str` | `""` | Keyword query for DuckDuckGo |
| `web_search_retry_count` | `int` (`>=0`) | `0` | Web search retry counter |
| `web_search_results` | `str` | `""` | Extracted web snippets |
| `generated_response` | `str` | `""` | Sanitized draft or final answer |
| `rag_retrieval_retry_count` | `int` (`>=0`) | `0` | Grounded generation retry counter |
| `support_status` | `"fully_supported" \| "partially_supported" \| "no_support" \| "initial"` | `"initial"` | Factual grounding verdict |
| `support_evidence` | `list[str]` | `[]` | Up to 3 verbatim supporting quotes |
| `utility_category` | `"useful" \| "not_useful" \| None` | `None` | Answer usefulness verdict |
| `utility_reason` | `str` | `""` | 1-line utility explanation |

### Node and Tool Ecosystem

| Node / Tool | Implementation | File | Purpose |
| :--- | :--- | :--- | :--- |
| `query_routing` | `query_routing_node` | `src/core/nodes.py` | Routes to local RAG, web search, or direct generation |
| `direct_generation` | `direct_generation_node` | `src/core/nodes.py` | Answers timeless general queries without retrieval |
| `rag_query_rewriting` | `rag_query_rewriting_node` | `src/core/nodes.py` | Rewrites queries for dense + BM25 search and resets loop counters |
| `rag_retrieval` | `rag_retrieval_node` | `src/core/nodes.py` | Invokes `HybridRetriever` with neighbor context expansion |
| `rag_retrieval_evaluation` | `rag_retrieval_evaluation_node` | `src/core/nodes.py` | Batch-grades topic relevance and drops off-topic chunks |
| `web_query_rewriting` | `web_query_rewriting_node` | `src/core/nodes.py` | Converts queries into 3 to 6 search-engine keywords |
| `web_search` | `web_search_node` / `web_search` | `src/core/nodes.py`, `src/core/tools.py` | Queries DuckDuckGo (`ddgs`) with `TTLCache` and retry handling |
| `web_search_extraction` | `web_search_extraction_node` | `src/core/nodes.py` | Extracts relevant facts or short-circuits on blank results |
| `grounded_generation` | `grounded_generation_node` | `src/core/nodes.py` | Drafts and refines answers anchored strictly to retrieved context |
| `support_evaluation` | `support_evaluation_node` | `src/core/nodes.py` | Verifies factual grounding across RAG, web, or combined context |
| `utility_assessment` | `utility_assessment_node` | `src/core/nodes.py` | Judges whether the grounded answer addresses the query |

## How It Works

For a query such as *"Explain SQL joins covered in the uploaded notes"*:

1. **Route**: `query_routing` inspects `<available_documents>` and selects `local_rag` (`invoke_rag_retrieval`).
2. **Rewrite and Retrieve**: `rag_query_rewriting` rewrites the query, and `rag_retrieval` runs `HybridRetriever` (ChromaDB + BM25 + RRF + `context_window` expansion).
3. **Grade or Fallback**: `rag_retrieval_evaluation` filters irrelevant chunks. If none remain, execution enters `web_search` (`web_subgraph`).
4. **Generate and Verify**: `grounded_generation` produces a strictly grounded answer, `support_evaluation` checks every claim (retrying up to `rag_retrieval_max_retries`), and `utility_assessment` confirms usefulness (retrying `rag_query_rewriting` up to `rag_query_rewriting_max_retries` on local RAG routes).
5. **Trace**: `main.py` streams updates to a UTC-timestamped JSONL trace in `files/artifacts/` and prints the final state with Rich.

## Configuration Reference

Pipeline hyperparameters and paths live in `config/params.yml`:

| Section | Key | Default | Description |
| :--- | :--- | :--- | :--- |
| `llm` | `model` / `thinking_level` / `max_output_tokens` / `timeout` | `"gemini-4-hydrogen"` / `"medium"` / `5000` / `60` | Chat model parameters |
| `embeddings` | `model` / `request_options.timeout` | `"gemini-embedding-2"` / `60` | Embedding model settings |
| `document_splitting` | `chunk_size` / `chunk_overlap` | `1000` / `200` | `RecursiveCharacterTextSplitter` settings |
| `retriever` | `search_type` / `k` / `alpha` / `rrf_k` / `context_window` | `"hybrid"` / `5` / `0.5` / `60` / `1` | Hybrid RRF and neighbor expansion settings |
| `retries` | `rag_retrieval_max_retries` / `rag_query_rewriting_max_retries` / `web_search_max_retries` | `1` / `1` / `1` | Maximum retry counts per reflection loop |
| `paths` | `files_dir` / `artifacts_dir` / `persist_directory` | `"files"` / `"artifacts"` / `"chroma_store"` | Repo-contained storage paths |
| `web_search` | `region` / `max_results` / `timeout` | `"us-en"` / `5` / `15` | DuckDuckGo search settings |
| `document_ingestion` | `max_file_size_mb` | `25` | Per-file ingestion size cap |
| `caching` | `enabled` / `llm_cache_enabled` / `llm_cache_backend` / `llm_cache_maxsize` / `llm_cache_sqlite_path` / `web_search_max_entries` / `web_search_ttl_seconds` | `true` / `true` / `"memory"` / `512` / `"files/cache/llm_cache.db"` / `256` / `600` | LLM (`memory` or `sqlite`) and web search TTL caching |

## Directory Structure

```text
osprey/
├── config/
│   ├── params.yml                 # Hyperparameters, paths, chunking, and retriever config
│   └── prompts.yml                # XML-sandboxed LLM prompts and instructions
├── files/
│   ├── artifacts/                 # Generated runtime JSONL traces
│   ├── cache/                     # Optional SQLite LLM cache directory
│   ├── documents/                 # Raw PDF, Markdown, and plain-text source documents
│   └── workflows/                 # Runtime workflow directory (ignored by Git)
├── notebooks/
│   └── print_workflow.ipynb       # Interactive workflow graph visualization
├── src/
│   ├── core/
│   │   ├── graph.py               # StateGraph assembly and compilation
│   │   ├── ingestion.py           # PDF, Markdown, and plain-text extraction helpers
│   │   ├── nodes.py               # RAG, web, evaluation, and generation nodes
│   │   ├── rag.py                 # RAGEngine: chunking, ChromaDB, and orphan sync
│   │   ├── retriever.py           # HybridRetriever (Chroma + BM25 + RRF)
│   │   ├── routing.py             # Pure conditional routing functions
│   │   ├── schema.py              # Pydantic State(BaseModel) and structured schemas
│   │   ├── tools.py               # DuckDuckGo web_search + TTL cache
│   │   └── web_graph.py           # Compiled web_subgraph with retry loop
│   ├── exception/                 # Custom exception hierarchy and traceback formatting
│   ├── logger/                    # Rotating file logger
│   ├── util/                      # cache, display, helpers, pdf_cleaning
│   └── config.py                  # AppPaths, SUPPORTED_DOCUMENT_SUFFIXES, get_params(), get_prompts()
├── scripts/
│   ├── clean_local_artifacts.py # Safe dry-run-by-default local artifact cleanup CLI
│   ├── eval_context_window.py     # Retrieval context_window evaluation CLI
│   ├── eval_dataset.json          # Evaluation query dataset
│   └── update_workflow_diagram.py # Mermaid diagram generator and README sync CLI
├── tests/
│   ├── conftest.py                # Offline test isolation (telemetry, logging, mock keys)
│   ├── core/                      # Unit tests mirroring src/core/
│   ├── util/                      # Unit tests for src/util/ and scripts/update_workflow_diagram.py
│   ├── test_clean_local_artifacts.py # Unit tests for scripts/clean_local_artifacts.py
│   ├── test_config.py             # Unit tests for src/config.py
│   ├── test_eval_context_window.py # Unit tests for scripts/eval_context_window.py
│   ├── test_exception.py          # Unit tests for src/exception/
│   ├── test_logger.py             # Unit tests for src/logger/
│   └── test_main.py               # Unit tests for main.py
├── main.py                        # Driver script entry point
├── pyproject.toml                 # Dependencies and ruff config
└── run_tests.sh                   # Quality gates and test runner
```

## Getting Started

```bash
# 1. Install dependencies
uv sync --frozen --all-extras --dev

# 2. Configure environment
cp .env.example .env
# Edit .env with your GOOGLE_API_KEY (and optional LangSmith settings:
# LANGCHAIN_API_KEY, LANGCHAIN_TRACING_V2="true" or "false" to disable, LANGCHAIN_PROJECT="osprey")

# 3. Add local documents (.pdf, .md, or .txt) under files/documents/

# 4. Run a query (or inspect the latest trace with --trace)
uv run python main.py --query "What documents are available?"

# 5. Run quality gates and tests
./run_tests.sh --no-sync
```

### Environment Variables

| Variable | Required | Default | Description |
| :--- | :--- | :--- | :--- |
| `GOOGLE_API_KEY` | Yes | (none) | Google Gemini API key for LLM and embeddings |
| `LANGCHAIN_API_KEY` | No | (none) | LangSmith API key for tracing |
| `LANGCHAIN_TRACING_V2` | No | `"true"` | Enable LangSmith tracing (`"false"` to disable) |
| `LANGCHAIN_PROJECT` | No | `"osprey"` | LangSmith project name |

## Troubleshooting and FAQ

### Missing or Invalid `GOOGLE_API_KEY` at Runtime

Add a valid `GOOGLE_API_KEY` to `.env` in the repository root. Offline unit tests use mock keys from `tests/conftest.py`.

### Empty Local Retrieval Results

Place `.pdf`, `.md`, or `.txt` files in `files/documents/` so `RAGEngine` indexes them into `chroma_store/`. Hidden dotfiles, unsupported extensions, oversized files, and symlinks pointing outside `files/documents/` are skipped.

### Web Search Timeouts or Rate Limits

Adjust `web_search.timeout` in `config/params.yml`. Repeated queries use `TTLCache`.

### Disabling LangSmith Tracing

Set `LANGCHAIN_TRACING_V2="false"` in `.env`.
