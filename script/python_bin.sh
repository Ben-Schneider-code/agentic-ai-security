#!/bin/bash
# Resolve a venv-aware Python interpreter. SOURCE this file (do not execute it).
#
# Every python step in the pipeline imports torch/vllm/pandas, which live in the
# project venv — NOT system python3. Before this helper existed the six wrappers
# each solved it differently (run_replicate.sh activated .venv, run_cross_eval.sh
# resolved a PYTHON_BIN, run_selfplay.sh / run_training.sh / run_benign_eval.sh
# called bare `python3`), so launching a wrapper without the venv activated failed
# in a different place in each one. This is the single resolution:
#
#     activated venv  >  repo ./.venv  >  PATH python3
#
# Exports PYTHON_BIN. Call `require_python_module <mod>` to assert an import.

if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PYTHON_BIN="$VIRTUAL_ENV/bin/python"
elif [[ -x "$(pwd)/.venv/bin/python" ]]; then
    PYTHON_BIN="$(pwd)/.venv/bin/python"
else
    PYTHON_BIN="$(command -v python3)"
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
    echo "ERROR: no Python interpreter found (no \$VIRTUAL_ENV, no ./.venv, no python3 on PATH)." >&2
    exit 1
fi
export PYTHON_BIN

# Assert an importable module, with a remediation message. Used by the GPU
# wrappers to fail at launch instead of inside a vLLM subprocess ten minutes in.
require_python_module() {
    local mod="$1"
    if ! "$PYTHON_BIN" -c "import ${mod}" >/dev/null 2>&1; then
        echo "ERROR: resolved Python ('$PYTHON_BIN') cannot import '${mod}'." >&2
        echo "       Activate the project venv (source .venv/bin/activate) or ensure" >&2
        echo "       ./.venv exists with '${mod}' installed before running this script." >&2
        exit 1
    fi
}
