#!/usr/bin/env bash
# AI624 Assignment 5: local setup for Linux or WSL2 (Ubuntu).
#
# Creates one Python virtual environment per notebook session (tvm, litert, llamacpp)
# plus one for Jupyter itself, and registers each session environment as a Jupyter
# kernel that sets AI624_SESSION. The notebook's install cell then installs the
# session's packages into whichever environment runs it.
#
# Usage:   bash setup_local.sh
# Options: AI624_ROOT=/path (default ~/ai624), PYTHON=python3.12 (default python3)
set -euo pipefail

ROOT="${AI624_ROOT:-$HOME/ai624}"
PY="${PYTHON:-python3}"
# Retry stalled downloads instead of hanging (seen on some WSL2 network setups).
export PIP_DEFAULT_TIMEOUT="${PIP_DEFAULT_TIMEOUT:-30}" PIP_RETRIES="${PIP_RETRIES:-10}"

if [ "$(uname -s)" != "Linux" ]; then
    echo "Run this inside Linux or WSL2 (Ubuntu), not on Windows or macOS." >&2
    exit 1
fi
"$PY" - <<'EOF'
import sys
if not (3, 10) <= sys.version_info[:2] <= (3, 13):
    sys.exit("Python 3.10 to 3.13 is required; found " + sys.version.split()[0]
             + ". Set PYTHON=python3.x to choose another interpreter.")
EOF
if ! "$PY" -c 'import ensurepip' 2>/dev/null; then
    echo "The venv module is incomplete. On Ubuntu: sudo apt install python3-venv" >&2
    exit 1
fi
for tool in git gcc g++ make; do
    command -v "$tool" >/dev/null || {
        echo "Missing $tool. On Ubuntu: sudo apt install git build-essential" >&2
        exit 1
    }
done

mkdir -p "$ROOT/venvs"

# Jupyter lives in its own environment, so it never conflicts with session packages.
if [ ! -x "$ROOT/venvs/jupyter/bin/jupyter" ]; then
    echo "== Creating the Jupyter environment"
    "$PY" -m venv "$ROOT/venvs/jupyter"
    "$ROOT/venvs/jupyter/bin/pip" install -q --upgrade pip
    "$ROOT/venvs/jupyter/bin/pip" install -q jupyterlab
fi

for s in tvm litert llamacpp; do
    v="$ROOT/venvs/$s"
    echo "== Session environment: $s ($v)"
    [ -x "$v/bin/python" ] || "$PY" -m venv "$v"
    "$v/bin/pip" install -q --upgrade pip
    "$v/bin/pip" install -q ipykernel
    "$v/bin/python" -m ipykernel install --user --name "ai624-$s" \
        --display-name "AI624 PA5 ($s)" --env AI624_SESSION "$s" >/dev/null
done

echo
echo "Kernels registered:"
"$ROOT/venvs/jupyter/bin/jupyter" kernelspec list | grep ai624 || true
cat <<EOF

Next steps:
  1. Start Jupyter:   $ROOT/venvs/jupyter/bin/jupyter lab
     (or open the folder in VS Code through the WSL extension)
  2. Open pa5_tutorial.ipynb and choose the kernel "AI624 PA5 (<session>)".
  3. Run all cells. The first run of each session installs its packages.

Disk: plan for about 20 GB free over the whole assignment.
EOF
if grep -qi microsoft /proc/version 2>/dev/null; then
    mem_gb=$(awk '/MemTotal/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)
    if [ "$mem_gb" -lt 10 ]; then
        cat <<EOF
WSL2 memory: this Linux VM sees about ${mem_gb} GB. Converting GPT-2 with litert-torch
can need more. To raise the limit, create %UserProfile%\\.wslconfig on Windows with
    [wsl2]
    memory=12GB
then run "wsl --shutdown" in PowerShell and reopen Ubuntu.
EOF
    fi
fi
