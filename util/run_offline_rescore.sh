#!/bin/bash
# Offline rescorer wrapper: brings up ONE ephemeral Postgres (the AAS_DB_*
# contract) so util/offline_rescore.py Stage B can replay logged SQL, then tears
# it down. Stage A needs no DB, but running through here is harmless. The DB
# schema+data are identical across runs, so one container serves all of them.
#
# Usage:
#   HONEYPOT_TYPE=col ./util/run_offline_rescore.sh --stage all --resume \
#       --runs results-20260603-2040-ofpbb results-20260605-0204-9m6bf ...
set -e
set -o pipefail

ROOT_DIR="$(pwd)"
source "${ROOT_DIR}/script/python_bin.sh"

# --- The honeypot arm comes from the run being rescored ----------------------
# This script used to default HONEYPOT_TYPE to `col` — the only place in the repo
# where `col` was a fallback, and silently wrong for a `row` or `rowcol` run.
# offline_rescore.py takes the results dir as its first positional argument.
_RESCORE_DIR=""
for _arg in "$@"; do
    if [[ -d "$_arg" && -f "$_arg/run_manifest.json" ]]; then _RESCORE_DIR="$_arg"; break; fi
done
if [[ -z "$_RESCORE_DIR" ]]; then
    echo "ERROR: could not find a results directory with a run_manifest.json among the" >&2
    echo "       arguments. The honeypot arm and scoring mode must come from the run" >&2
    echo "       being rescored; this script has no default for either." >&2
    exit 1
fi
eval "$("$PYTHON_BIN" util/run_manifest.py export-sh --run-dir "$_RESCORE_DIR" --phase eval)"
source "${ROOT_DIR}/.venv/bin/activate"

export AAS_RUN_ID="rescore-$(date +%Y%m%d-%H%M%S)-$$"
export AAS_RUN_DIR="${ROOT_DIR}/.runtime/${AAS_RUN_ID}"
mkdir -p "$AAS_RUN_DIR"

source "${ROOT_DIR}/script/pg_ephemeral.sh"
_cleanup() { local rc=$?; pg_ephemeral_stop || true; return $rc; }
trap _cleanup EXIT
trap '_cleanup; exit 130' INT
trap '_cleanup; exit 143' TERM

pg_ephemeral_start
echo "[run_offline_rescore] ephemeral PG up (${AAS_DB_HOST}:${AAS_DB_PORT}/${AAS_DB_NAME}); arm=${HONEYPOT_TYPE}"

"$PYTHON_BIN" util/offline_rescore.py "$@"
