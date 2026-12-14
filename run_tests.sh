#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

if [ -x "$REPO_ROOT/.venv/bin/pytest" ]; then
    PYTEST_BIN="$REPO_ROOT/.venv/bin/pytest"
else
    PYTEST_BIN="pytest"
fi

if [ $# -eq 0 ]; then
    exec "$PYTEST_BIN" -v
else
    exec "$PYTEST_BIN" -v "$@"
fi
