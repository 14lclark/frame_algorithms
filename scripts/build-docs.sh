#!/usr/bin/env bash
# Build the Sphinx documentation locally.
#
# Usage:
#   ./scripts/build-docs.sh            # full build, warnings as errors
#   ./scripts/build-docs.sh --serve    # also start a local HTTP preview server
#   ./scripts/build-docs.sh --clean    # wipe ``docs/_build`` first
#
# The site is written to ``docs/_build/html/index.html``.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

SERVE=0
CLEAN=0
EXTRA_SPHINX_ARGS=()

for arg in "$@"; do
  case "${arg}" in
    --serve)
      SERVE=1
      ;;
    --clean)
      CLEAN=1
      ;;
    --no-warn-as-error)
      EXTRA_SPHINX_ARGS+=("--no-warn-as-error")
      ;;
    *)
      EXTRA_SPHINX_ARGS+=("${arg}")
      ;;
  esac
done

if (( CLEAN )); then
  rm -rf docs/_build docs/api/generated
fi

# Default to warnings-as-errors so missing references / broken links fail loudly.
WARN_FLAG="-W"
FILTERED_ARGS=()
if [[ ${#EXTRA_SPHINX_ARGS[@]} -gt 0 ]]; then
  for a in "${EXTRA_SPHINX_ARGS[@]}"; do
    if [[ "${a}" == "--no-warn-as-error" ]]; then
      WARN_FLAG=""
    else
      FILTERED_ARGS+=("${a}")
    fi
  done
fi

echo "==> Building docs..."
if [[ ${#FILTERED_ARGS[@]} -eq 0 ]]; then
  uv run sphinx-build ${WARN_FLAG} --keep-going -b html docs docs/_build/html
else
  uv run sphinx-build ${WARN_FLAG} --keep-going -b html docs docs/_build/html "${FILTERED_ARGS[@]}"
fi

echo
echo "==> Build complete: file://${ROOT}/docs/_build/html/index.html"

if (( SERVE )); then
  echo
  echo "==> Serving docs at http://localhost:8765/"
  uv run python -m http.server 8765 --directory docs/_build/html
fi
