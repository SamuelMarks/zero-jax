#!/bin/bash
set -e
export UV_DYNAMIC_VERSIONING_BYPASS="2.2.0"
export PDM_BUILD_SCM_VERSION="2.2.0"
echo "Setting up local editable environment..."
if [ -z "${VIRTUAL_ENV:-}" ] && [ ! -d ".venv" ] && command -v uv >/dev/null 2>&1; then
  uv venv --python 3.12 --seed .venv
fi
PIP_BIN="pip"
if [ -x ".venv/bin/pip" ]; then
  PIP_BIN=".venv/bin/pip"
fi
"$PIP_BIN" install -r requirements.txt -r requirements-dev.txt
"$PIP_BIN" install --no-deps -r requirements-test.txt
"$PIP_BIN" install --no-deps -e .
echo "Done!"
