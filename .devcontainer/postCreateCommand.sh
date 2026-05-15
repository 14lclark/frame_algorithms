#!/usr/bin/env bash
# Dev container: /workspace is the host bind mount. On Linux, Dev Containers remaps
# vscode UID/GID to the host user (see devcontainer.json); no mass chown on /workspace.
set -euo pipefail
cd /workspace
[[ -f pyproject.toml ]] || {
  echo "frameflow-post-create: expected /workspace/pyproject.toml (check host→/workspace volume)" >&2
  exit 1
}
echo "frameflow-post-create: uv sync --group dev in $(pwd)"
exec uv sync --group dev
