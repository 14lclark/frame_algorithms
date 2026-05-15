#!/usr/bin/env bash
# Lint, format check, typecheck, and test. Run from repo root: ./scripts/verify.sh
#
# Resolves the project virtualenv in this order (override with VENV_PATH):
#   1. $VENV_PATH if set
#   2. ./.venv/  (default for uv and common for pip)
#   3. ./venv/   (optional)
#
# If a venv is found: sources its activate script so ruff/mypy/pytest run from it.
# If not, but uv is available: runs uv run (handy when you use uv without activating).
# Override: VENV_PATH=/abs/path/to/env ./scripts/verify.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

resolve_venv() {
  if [[ -n "${VENV_PATH:-}" ]]; then
    printf "%s" "$VENV_PATH"
    return
  fi
  if [[ -f "$ROOT/.venv/bin/activate" ]]; then
    printf "%s" "$ROOT/.venv"
    return
  fi
  if [[ -f "$ROOT/venv/bin/activate" ]]; then
    printf "%s" "$ROOT/venv"
    return
  fi
  printf ""
}

RESOLVED="$(resolve_venv)"

if [[ -n "$RESOLVED" && -f "${RESOLVED}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${RESOLVED}/bin/activate"
  ruff check src tests examples
  ruff format --check src tests examples
  MYPYPATH="${ROOT}/src" mypy -p frameflow
  MYPYPATH="${ROOT}/src" mypy tests/
  pytest tests
  pytest --doctest-modules src/frameflow/frame/metrics.py src/frameflow/frame/derived.py
elif command -v uv >/dev/null 2>&1; then
  uv run ruff check src tests examples
  uv run ruff format --check src tests examples
  MYPYPATH="${ROOT}/src" uv run mypy -p frameflow
  MYPYPATH="${ROOT}/src" uv run mypy tests/
  uv run pytest tests
  uv run pytest --doctest-modules src/frameflow/frame/metrics.py src/frameflow/frame/derived.py
else
  echo "No venv at ${ROOT}/.venv or ${ROOT}/venv (set VENV_PATH=...) and 'uv' not found." >&2
  echo "Create a venv and install dev tools, then re-run:" >&2
  echo "  python3 -m venv .venv && source .venv/bin/activate && pip install -e '.[dev]'" >&2
  echo "Falling back to: python3 -m ruff / mypy / pytest" >&2
  python3 -m ruff check src tests examples
  python3 -m ruff format --check src tests examples
  MYPYPATH="${ROOT}/src" python3 -m mypy -p frameflow
  MYPYPATH="${ROOT}/src" python3 -m mypy tests/
  python3 -m pytest tests
  python3 -m pytest --doctest-modules src/frameflow/frame/metrics.py src/frameflow/frame/derived.py
fi
