#!/bin/bash
# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

set -euo pipefail

PERSONA_ONLY=0
case "${1:-}" in
    --persona-only) PERSONA_ONLY=1 ;;
    "") ;;
    *) echo "Usage: bash setup.sh [--persona-only]" >&2; exit 2 ;;
esac
if [ "$#" -gt 1 ]; then
    echo "Usage: bash setup.sh [--persona-only]" >&2
    exit 2
fi

# Pick a Python >= 3.12 interpreter (prefer python3.12 explicitly).
PYTHON_BIN="${PYTHON_BIN:-}"
if [ -z "$PYTHON_BIN" ]; then
    for candidate in python3.12 python3; do
        if command -v "$candidate" >/dev/null 2>&1 && \
           "$candidate" -c "import sys; sys.exit(0 if sys.version_info >= (3, 12) else 1)"; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi
if [ -z "$PYTHON_BIN" ]; then
    echo "Error: Python 3.12 or higher is required. Install it (e.g. 'sudo apt install python3.12 python3.12-venv') and rerun." >&2
    exit 1
fi
echo "Using Python: $($PYTHON_BIN --version) ($(command -v $PYTHON_BIN))"

# Verify the venv module is functional (catches missing python3.12-venv on Debian/Ubuntu).
if ! "$PYTHON_BIN" -m venv --help >/dev/null 2>&1 || \
   ! "$PYTHON_BIN" -c "import ensurepip" >/dev/null 2>&1; then
    echo "Error: '$PYTHON_BIN' cannot create venvs. On Debian/Ubuntu run: sudo apt install ${PYTHON_BIN}-venv" >&2
    exit 1
fi

# Set REPO_DIR to the directory of this script
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/" && pwd)"
ASE_DATA_DIR="${ASE_DATA_DIR:-$REPO_DIR/data}"
export ASE_DATA_DIR

cd "$REPO_DIR"

# Create and activate venv if not already active
if [ -z "${VIRTUAL_ENV:-}" ]; then
    if [ ! -d ".venv" ]; then
        "$PYTHON_BIN" -m venv .venv
    fi
    # shellcheck disable=SC1091
    source .venv/bin/activate
fi

# Install torch from the same index and version as Dockerfile
TORCH_VERSION=2.8.0
TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
pip install --no-cache-dir --index-url "$TORCH_INDEX_URL" --extra-index-url https://pypi.org/simple "torch==${TORCH_VERSION}"
if [ "$PERSONA_ONLY" -eq 1 ]; then
    python -m pip install -e .
else
    python -m pip install -e '.[upstream]'
fi

echo "ASE_DATA_DIR is set to $ASE_DATA_DIR"
mkdir -p "$ASE_DATA_DIR"

cd "$ASE_DATA_DIR"
if [ ! -d "persona_vectors" ]; then
    git clone https://github.com/safety-research/persona_vectors
    git -C persona_vectors checkout -b 5faebb1 5faebb1c94b60509acb2f118d8ae85ab3b522fb4
else
    echo "persona_vectors repo already exists, skipping clone."
fi

if [ "$PERSONA_ONLY" -eq 1 ]; then
    echo "Persona PSI environment installed; existing data and checkpoints preserved."
    exit 0
fi

if [ ! -d "google-research/instruction_following_eval" ]; then
    git clone --filter=blob:none --no-checkout https://github.com/google-research/google-research.git
    (
        cd google-research
        git sparse-checkout init --cone
        git sparse-checkout set instruction_following_eval
        git checkout
    )
    pip install 'absl-py==2.3.1' 'langdetect==1.0.9' 'nltk==3.9.2' 'immutabledict==4.2.2'
else
    echo "instruction_following_eval repo already exists, skipping clone."
fi

if [ ! -d llm-steer-instruct ]; then
    git clone https://github.com/microsoft/llm-steer-instruct
else
    echo "llm-steer-instruct repo already exists, skipping clone."
fi

if [ ! -d axbench ]; then
    git clone https://github.com/stanfordnlp/axbench
    (
        cd axbench
        git checkout -b pinned c01a22adcc6a2e1d3ec663c7577afac85ae03771
        cp -r "$REPO_DIR/axbench_patch/." .
        "$PYTHON_BIN" -m venv .venv
        # shellcheck disable=SC1091
        source .venv/bin/activate
        pip install --upgrade pip setuptools wheel
        # Pin a CUDA 12.x torch build; the latest torch on PyPI may require a newer driver.
        pip install --index-url https://download.pytorch.org/whl/cu124 --extra-index-url https://pypi.org/simple 'torch==2.5.1'
        pip install -e .
        pip install stanza
        deactivate
    )
else
    echo "axbench repo already exists, skipping clone."
fi
