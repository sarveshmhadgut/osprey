#!/usr/bin/env bash
set -euo pipefail

FIX=0
NO_SYNC=0
CI_MODE=0

for arg in "$@"; do
  case "$arg" in
    --fix)
      FIX=1
      ;;
    --no-sync)
      NO_SYNC=1
      ;;
    --ci)
      CI_MODE=1
      ;;
    *)
      echo "Unknown option: $arg"
      echo "Usage: $0 [--fix] [--no-sync] [--ci]"
      exit 1
      ;;
  esac
done

if [[ "$NO_SYNC" -eq 0 ]]; then
  echo "==> Syncing dependencies..."
  uv sync --frozen --all-extras --dev
fi

if [[ "$FIX" -eq 1 ]]; then
  echo "==> Running ruff check --fix..."
  uv run ruff check --fix src tests scripts main.py notebooks/print_workflow.ipynb
  echo "==> Running ruff format..."
  uv run ruff format src tests scripts main.py notebooks/print_workflow.ipynb
else
  echo "==> Running ruff check..."
  uv run ruff check src tests scripts main.py notebooks/print_workflow.ipynb
  echo "==> Running ruff format --check..."
  uv run ruff format --check src tests scripts main.py notebooks/print_workflow.ipynb
fi

echo "==> Running markdown lint..."
if command -v markdownlint-cli2 >/dev/null 2>&1; then
  markdownlint-cli2 README.md AGENTS.md
else
  npx --yes markdownlint-cli2@0.24.2 README.md AGENTS.md
fi

echo "==> Running mypy..."
uv run mypy src tests scripts main.py --explicit-package-bases --ignore-missing-imports

echo "==> Running compileall..."
uv run python -m compileall -q src tests scripts main.py

echo "==> Validating notebook syntax..."
uv run python -c "import ast, json; from pathlib import Path; nb = json.loads(Path('notebooks/print_workflow.ipynb').read_text(encoding='utf-8')); [ast.parse(''.join(cell['source'])) for cell in nb['cells'] if cell['cell_type'] == 'code']"

if [[ "$CI_MODE" -eq 1 ]]; then
  echo "==> Verifying workflow diagram..."
  GOOGLE_API_KEY="goofy-ahh-google-key" \
  LANGCHAIN_API_KEY="goofy-ahh-langchain-key" \
  LANGCHAIN_TRACING_V2="false" \
  LANGSMITH_TRACING="false" \
  OSPREY_DISABLE_FILE_LOGGING="1" \
  uv run python -m scripts.update_workflow_diagram --check
else
  echo "==> Updating workflow diagram..."
  GOOGLE_API_KEY="goofy-ahh-google-key" \
  LANGCHAIN_API_KEY="goofy-ahh-langchain-key" \
  LANGCHAIN_TRACING_V2="false" \
  LANGSMITH_TRACING="false" \
  OSPREY_DISABLE_FILE_LOGGING="1" \
  uv run python -m scripts.update_workflow_diagram
fi

echo "==> Running pytest (offline with mock keys)..."
GOOGLE_API_KEY="goofy-ahh-google-key" \
LANGCHAIN_API_KEY="goofy-ahh-langchain-key" \
uv run pytest -v

if [[ "$CI_MODE" -eq 1 ]]; then
  echo "==> Running dependency vulnerability scan..."
  # Unpatched upstream in chromadb 1.5.9 / orjson 3.13.0; re-check on lockfile upgrades
  uv export --frozen --no-hashes | uvx pip-audit==2.10.1 -r /dev/stdin --no-deps --disable-pip \
    --ignore-vuln PYSEC-2026-311 \
    --ignore-vuln PYSEC-2026-3813 \
    --ignore-vuln PYSEC-2026-3814 \
    --ignore-vuln PYSEC-2026-3815 \
    --ignore-vuln PYSEC-2026-4403 \
    --ignore-vuln PYSEC-2026-4404 \
    --ignore-vuln PYSEC-2026-4405 \
    --ignore-vuln PYSEC-2026-4406
fi

echo "==> All checks passed!"
