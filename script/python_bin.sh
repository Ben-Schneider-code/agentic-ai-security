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
# Exports PYTHON_BIN, and redirects TMPDIR / the Triton + Inductor compile caches
# off the host's shared /tmp into <repo>/.runtime/cache (see below).
#
# Call `require_python_module <mod>` to assert an import, and
# `require_free_space <dir> <mib> <label>` to assert scratch space, before
# anything allocates a GPU.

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

# --- Private scratch: never depend on the shared /tmp ------------------------
# vLLM startup runs torch.compile -> Inductor -> Triton, and Triton shells out to
# gcc to build its CUDA driver shim. Both the build dir and gcc's intermediate
# assembly used to land in the host's shared /tmp. On 2026-08-30 a co-tenant filled
# it and the blue cross-eval server died 107s into startup, AFTER its weights were
# loaded and the GPU was allocated:
#
#     cuda_utils.c:414:1: fatal error: error writing to /tmp/ccO7ylXX.s:
#                         No space left on device
#
# Worse, Python's tempfile silently falls back to os.getcwd() when /tmp, /var/tmp
# and /usr/tmp are all unwritable, so the same failure litters the repo root with
# tmpXXXXXXXX/ dirs. gcc has no such fallback and simply dies.
#
# Redirecting TMPDIR fixes both halves (Python checks TMPDIR/TEMP/TMP; gcc checks
# TMPDIR/TMP/TEMP). These MUST be exported: the gcc that needs them is four levels
# down — bash -> `setsid env` -> vLLM -> Triton -> gcc — and start_vllm.py's
# build_env() does os.environ.copy(), so the training fleet inherits them too.
#
# Deliberately shared across runs rather than living under .runtime/$AAS_RUN_ID
# like VLLM_CACHE_DIR: these are compile caches, and a per-run path would force a
# full torch.compile on every single launch. .runtime/ is already gitignored.
#
# The repo lives on NFS here, which is fine for these caches (they are written
# once and read back), but AAS_SCRATCH_ROOT is overridable so a local disk can be
# used instead if Triton's cache locking ever misbehaves over NFS.
AAS_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
AAS_SCRATCH_ROOT="${AAS_SCRATCH_ROOT:-${AAS_REPO_ROOT}/.runtime/cache}"
export TMPDIR="${AAS_SCRATCH_ROOT}/tmp"
export TRITON_CACHE_DIR="${AAS_SCRATCH_ROOT}/triton"
export TORCHINDUCTOR_CACHE_DIR="${AAS_SCRATCH_ROOT}/inductor"
if ! mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"; then
    echo "ERROR: cannot create scratch dirs under '${AAS_SCRATCH_ROOT}'." >&2
    exit 1
fi

# Assert free space on the filesystem backing <dir>. The /tmp exhaustion above is
# checkable in milliseconds; check it before allocating a GPU rather than two
# minutes into vLLM init. Mirrors require_python_module: state the problem, then
# the remediation.
#
#   require_free_space <dir> <min_mib> <label>
require_free_space() {
    local dir="$1" min_mib="$2" label="$3"
    local avail_kib avail_mib tmp_mib

    avail_kib="$(df -Pk "$dir" 2>/dev/null | awk 'NR==2 {print $4}')"
    if [[ -z "$avail_kib" ]]; then
        echo "ERROR: cannot determine free space for ${label} ('$dir')." >&2
        exit 1
    fi
    avail_mib=$(( avail_kib / 1024 ))
    if (( avail_mib < min_mib )); then
        echo "ERROR: ${label} ('$dir') has ${avail_mib} MiB free; ${min_mib} MiB required." >&2
        echo "       vLLM startup shells out to gcc for Triton's CUDA shim and dies with" >&2
        echo "       'No space left on device' partway through model init — after the GPU" >&2
        echo "       has already been allocated. Refusing to start." >&2
        echo "       Free space (compile caches live under ${AAS_SCRATCH_ROOT}), or lower" >&2
        echo "       the bar with AAS_MIN_FREE_MIB=<mib>." >&2
        exit 1
    fi

    # Even with TMPDIR redirected, docker (ephemeral Postgres), lsof and curl still
    # use the shared /tmp. Warn but do not block: they need far less room.
    tmp_mib="$(df -Pk /tmp 2>/dev/null | awk 'NR==2 {print int($4/1024)}')"
    if [[ -n "$tmp_mib" ]] && (( tmp_mib < 256 )); then
        echo "WARNING: shared /tmp has only ${tmp_mib} MiB free. TMPDIR is redirected to" >&2
        echo "         '${TMPDIR}', but docker/lsof/curl still use /tmp." >&2
    fi
}
