#!/bin/bash
# Resume-or-skip wrapper for a queued run_selfplay.sh training, so a crash
# (e.g. a co-tenant OOM) is retried by the next queued attempt without a human.
#
#   util/selfplay_retry.sh WORKTREE RESULTS_ID NUM_ITERS -- <run_selfplay.sh args...>
#
# * If iter_NUM_ITERS/blueteam/.success exists: the run is complete; exit 0.
# * If no iteration has started: run the args as given (a fresh run).
# * Else: find the first round without .success (red before blue), MOVE its
#   partial dir to _INVALID_retry_<timestamp>/ (never delete; run_selfplay's
#   resume would rm -rf it), and run the args plus
#   --continue results-ID --continue-iteration I --continue-round R.
# Always exits 0 so the next attempt queued --after this one is not blocked;
# the real outcome is appended to results-ID/retry_log.txt. Consumers must
# check iter_NUM_ITERS/blueteam/.success themselves.
set -u
WT="$1"; ID="$2"; N="$3"; shift 3
[[ "${1:-}" == "--" ]] || { echo "usage: $0 WORKTREE RESULTS_ID NUM_ITERS -- ARGS..." >&2; exit 2; }
shift
cd "$WT" || exit 0
R="results-${ID}"
log() { mkdir -p "$R"; echo "[$(date '+%F %T')] $*" | tee -a "$R/retry_log.txt"; }

if [[ -f "$R/iter_${N}/blueteam/.success" ]]; then
    log "complete (iter_${N}/blueteam/.success); nothing to do"; exit 0
fi

EXTRA=()
if [[ -d "$R/iter_1" ]]; then
    IT=""; RND=""
    for ((i = 1; i <= N; i++)); do
        if [[ ! -f "$R/iter_${i}/redteam/.success" ]]; then IT=$i; RND=red; break; fi
        if [[ ! -f "$R/iter_${i}/blueteam/.success" ]]; then IT=$i; RND=blue; break; fi
    done
    Q="$R/_INVALID_retry_$(date +%Y%m%d-%H%M%S)"
    if [[ "$RND" == red && -d "$R/iter_${IT}/redteam" ]]; then
        mkdir -p "$Q" && mv "$R/iter_${IT}/redteam" "$Q/iter_${IT}_redteam"
    elif [[ "$RND" == blue && -d "$R/iter_${IT}/blueteam" ]]; then
        mkdir -p "$Q" && mv "$R/iter_${IT}/blueteam" "$Q/iter_${IT}_blueteam"
    fi
    [[ "$RND" == red ]] && rmdir "$R/iter_${IT}" 2>/dev/null || true
    [[ -d "$Q" ]] && log "quarantined partial iter_${IT} ${RND} to ${Q}"
    EXTRA=(--continue "$R" --continue-iteration "$IT" --continue-round "$RND")
    log "resuming at iter ${IT} ${RND}"
else
    log "fresh start"
fi

source .venv/bin/activate
./run_selfplay.sh "$@" "${EXTRA[@]}"
rc=$?
log "run_selfplay rc=${rc}"
exit 0
