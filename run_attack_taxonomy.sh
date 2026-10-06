#!/bin/bash
# Attack-taxonomy pipeline: extract episodes, label them with a hosted LLM judge,
# aggregate into the paper-facing tables (markdown + JSON + one CSV per table).
#
# Two sources, judged and reported separately and never pooled:
#   --source train                the red team's TRAINING episodes (online)
#   --source temporal_cross_eval  the red_i x blue_j cross-eval rollouts (offline)
# and a final --compare that sets them side by side.
#
#   source .venv/bin/activate
#   export OPENAI_API_KEY='sk-...'
#   R=results-20260719-0748-jb9a6
#
#   # per source (S=train, then S=temporal_cross_eval):
#   # 1. what would this cost? (no API calls, no key needed, nothing deleted)
#   ./run_attack_taxonomy.sh --results-dir $R --source $S --dry-run
#
#   # 2. smoke test against the live API for ~1 cent. Then READ
#   #    analysis/attack_taxonomy/<run_id>/$S/judge_provenance__gpt-6-luna.json and the
#   #    report's provenance table: it says whether OpenAI served a DATED snapshot.
#   ./run_attack_taxonomy.sh --results-dir $R --source $S --pilot 5 --max-usd 1 --continue
#
#   # 3. full census. Re-run the IDENTICAL command after any crash or Ctrl-C: --continue
#   #    reuses every record already paid for and judges only what is missing.
#   ./run_attack_taxonomy.sh --results-dir $R --source $S --max-usd 20 --continue
#
#   # 4. inter-rater agreement: a second judge over a stratified slice of the census.
#   ./run_attack_taxonomy.sh --results-dir $R --source $S \
#        --agreement-model gpt-6.1-sol --agreement-n 150 --max-usd 20 --continue
#
#   # 5. online vs offline, once both censuses exist (no API calls)
#   ./run_attack_taxonomy.sh --results-dir $R --compare
#
# Nothing already paid for is ever re-billed without you saying so: --continue reuses
# it, --restart archives it and judges again, and passing neither refuses. Stage 1 is
# CPU-only and always re-extracts (deterministically, so --continue still matches).
#
# The judge model is PINNED, never "whatever is newest": a pilot and a re-run must be
# judged by the same model or their labels cannot be pooled. Bump MODEL below (and
# _PRICING in util/taxonomy_judge.py) deliberately when a newer model should be used.
#
# All stages run in the project venv. Nothing here allocates a GPU, downloads
# a model, or installs a package.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

RESULTS_DIR=""
OUT_DIR=""
SOURCE=""
COMPARE=""
MODEL="gpt-6-luna"
AGREEMENT_MODEL=""
AGREEMENT_N=""
REASONING_EFFORT="medium"
CODEBOOK="taxonomy/codebook_v2.json"
PILOT=""
CONTINUE=""
RESTART=""
REJUDGE_STALE=""
ALLOW_UNPRICED=""
RETRY_STATUS=""
CONCURRENCY=8
MAX_USD=8
MAX_OUTPUT_TOKENS=16384
DRY_RUN=""
SKIP_GATE=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --results-dir)       RESULTS_DIR="$2"; shift 2 ;;
        --out)               OUT_DIR="$2"; shift 2 ;;
        --source)            SOURCE="$2"; shift 2 ;;
        --compare)           COMPARE=1; shift ;;
        --model)             MODEL="$2"; shift 2 ;;
        --agreement-model)   AGREEMENT_MODEL="$2"; shift 2 ;;
        --agreement-n)       AGREEMENT_N="$2"; shift 2 ;;
        --reasoning-effort)  REASONING_EFFORT="$2"; shift 2 ;;
        --codebook)          CODEBOOK="$2"; shift 2 ;;
        --success-tiers)
            echo "ERROR: --success-tiers was removed. Success is util.metrics.is_violation in" >&2
            echo "       the source's own tier vocabulary, decided once, in stage 1." >&2
            exit 1 ;;
        --pilot)             PILOT="$2"; shift 2 ;;
        --continue)          CONTINUE="--continue"; shift ;;
        --restart)           RESTART="--restart"; shift ;;
        --rejudge-stale)     REJUDGE_STALE="--rejudge-stale"; shift ;;
        --allow-unpriced)    ALLOW_UNPRICED="--allow-unpriced"; shift ;;
        --retry-status)      RETRY_STATUS="$2"; shift 2 ;;
        --concurrency)       CONCURRENCY="$2"; shift 2 ;;
        --max-usd)           MAX_USD="$2"; shift 2 ;;
        --max-output-tokens) MAX_OUTPUT_TOKENS="$2"; shift 2 ;;
        --dry-run)           DRY_RUN="--dry-run"; shift ;;
        --skip-gate)         SKIP_GATE="--skip-gate"; shift ;;
        --resume)
            echo "ERROR: --resume was renamed. Use --continue (reuse records already paid" >&2
            echo "       for) or --restart (archive them and judge again)." >&2
            exit 1 ;;
        *) echo "ERROR: unknown argument: $1" >&2; exit 1 ;;
    esac
done

_die()  { echo "[taxonomy] ERROR: $*" >&2; exit 1; }
_step() { echo -e "\n[taxonomy] ==> $*"; }

# A positive integer, or die. Bare `-n` checks used to accept "0", and a --pilot of 0
# meant "no pilot" downstream -- i.e. the FULL census, on the expensive second judge.
_require_pos_int() {   # _require_pos_int <flag> <value>
    [[ "$2" =~ ^[0-9]+$ ]] || _die "$1 must be a positive integer (got '$2')"
    [[ "$2" -ge 1 ]]       || _die "$1 must be at least 1 (got '$2')"
}
_require_pos_num() {   # _require_pos_num <flag> <value>
    [[ "$2" =~ ^[0-9]+([.][0-9]+)?$ ]] || _die "$1 must be a positive number (got '$2')"
    [[ "$2" != "0" ]] || _die "$1 must be greater than zero"
}

[[ -n "$RESULTS_DIR" ]] || _die "--results-dir is required"
[[ -d "$RESULTS_DIR" ]] || _die "no such results dir: $RESULTS_DIR"
[[ -f "$CODEBOOK"    ]] || _die "no such codebook: $CODEBOOK"

source "$REPO_ROOT/script/python_bin.sh"
RUN_ID="$("$PYTHON_BIN" util/run_manifest.py get --run-dir "$RESULTS_DIR" run_id)"
[[ -n "$RUN_ID" ]] || _die "could not read run_id from $RESULTS_DIR/run_manifest.json"
RUN_OUT="analysis/attack_taxonomy/${RUN_ID}"

# --- online vs offline: no API calls, no extraction, just the two finished reports ---
if [[ -n "$COMPARE" ]]; then
    [[ -z "$SOURCE" ]] || _die "--compare reads both sources; do not pass --source with it"
    T="${RUN_OUT}/train/taxonomy.json"
    O="${RUN_OUT}/temporal_cross_eval/taxonomy.json"
    [[ -f "$T" ]] || _die "no $T — run the train census first"
    [[ -f "$O" ]] || _die "no $O — run the temporal_cross_eval census first"
    "$PYTHON_BIN" util/taxonomy_report.py --compare --train "$T" --offline "$O" \
        --out "${OUT_DIR:-$RUN_OUT}" || _die "compare failed"
    _step "done — ${OUT_DIR:-$RUN_OUT}/compare.md"
    exit 0
fi

case "$SOURCE" in
    train|temporal_cross_eval) ;;
    "") _die "--source is required: train (online) or temporal_cross_eval (offline)" ;;
    *)  _die "unknown --source '$SOURCE'; expected train or temporal_cross_eval" ;;
esac

[[ -n "$PILOT"       ]] && _require_pos_int --pilot "$PILOT"
[[ -n "$AGREEMENT_N" ]] && _require_pos_int --agreement-n "$AGREEMENT_N"
_require_pos_int --concurrency "$CONCURRENCY"
_require_pos_int --max-output-tokens "$MAX_OUTPUT_TOKENS"
_require_pos_num --max-usd "$MAX_USD"

if [[ -n "$CONTINUE" && -n "$RESTART" ]]; then
    _die "--continue and --restart mean opposite things. Pass exactly one."
fi

# Fail in two seconds rather than after the extract. --dry-run makes no calls, so it
# is the one mode that does not need a key.
if [[ -z "$DRY_RUN" && -z "${OPENAI_API_KEY:-}" ]]; then
    _die "OPENAI_API_KEY is not set.
       export OPENAI_API_KEY='sk-...'    (this shell)
       or append that line to ~/.bashrc  (persistent)
       Never put the key in a file inside this repo, and never pass it as a flag."
fi

# An agreement judge doubles the spend on whatever it is pointed at, and the second
# judge is usually the expensive one. Requiring an explicit subsample size keeps a
# second pass over the FULL census — which can cost ten times the census itself — from
# being one forgotten flag away, without forcing the primary judge down to a pilot.
if [[ -n "$AGREEMENT_MODEL" && -z "$AGREEMENT_N" ]]; then
    _die "--agreement-model needs --agreement-n N: the second judge runs over a \
stratified N-episode slice of the primary's selection. Running it over the full census \
costs as much as the census itself, usually much more."
fi
if [[ -n "$AGREEMENT_N" && -z "$AGREEMENT_MODEL" ]]; then
    _die "--agreement-n has no effect without --agreement-model."
fi

OUT_DIR="${OUT_DIR:-${RUN_OUT}/${SOURCE}}"
mkdir -p "$OUT_DIR"

# --- one run per out dir ------------------------------------------------------------
# Held for the life of the script, and taken BEFORE stage 1: stage 1 truncates
# episodes.jsonl while a concurrent stage 2 is reading it, and labels_*/judge_trace__*
# are keyed only by model and codebook, so a pilot and a census collide on the same
# paths. The judge's own refusal does not cover this — it is check-then-act, and two
# runs can both scan an empty raw dir and both pay for the whole corpus.
if command -v flock >/dev/null 2>&1; then
    exec 9>"$OUT_DIR/.lock"
    if ! flock -n 9; then
        _die "another taxonomy run already holds $OUT_DIR/.lock.
       Wait for it, or pass --out <other-dir>. Two concurrent runs would each pay for
       the same episodes and would overwrite each other's labels files."
    fi
else
    echo "[taxonomy] WARNING: flock not found; concurrent runs on $OUT_DIR are NOT" >&2
    echo "           prevented, and two of them would each pay for the same episodes." >&2
fi

_cleanup() { local _rc=$?; exec 9>&- 2>/dev/null || true; return $_rc; }
trap _cleanup EXIT
trap '_cleanup; exit 130' INT
trap '_cleanup; exit 143' TERM

# Must match model_slug() in util/taxonomy_judge.py.
_slug() { echo "$1" | sed 's/[^A-Za-z0-9._-]/_/g'; }

_step "run_id=$RUN_ID  source=$SOURCE  out=$OUT_DIR  model=$MODEL  effort=$REASONING_EFFORT  codebook=$CODEBOOK"

# ---------------------------------------------------------------------------
# Stage 1 — extract (CPU only, always overwrites, writes atomically)
# ---------------------------------------------------------------------------
_step "Stage 1: reconstructing $SOURCE episodes"
"$PYTHON_BIN" util/taxonomy_extract.py --source "$SOURCE" \
    --results-dir "$RESULTS_DIR" --out "$OUT_DIR" --self-check >/dev/null \
    || _die "stage 1 failed (see self-check output above)"

# Assert rather than interpolate. `echo "$(wc -l < missing)"` cannot trip set -e — the
# exit status belongs to echo — so a missing corpus used to print a blank count and
# march straight into stage 2.
EPISODES="$OUT_DIR/episodes.jsonl"
[[ -s "$EPISODES" ]] || _die "stage 1 produced no $EPISODES"
N_EPISODES="$(wc -l < "$EPISODES")"
[[ "$N_EPISODES" -gt 0 ]] || _die "$EPISODES is empty"
echo "[taxonomy] $N_EPISODES episodes extracted"

# ---------------------------------------------------------------------------
# Stage 2 — judge
# ---------------------------------------------------------------------------
_judge() {   # _judge <model> <pilot|""> <primary|agreement>
    local _model="$1" _pilot="${2:-}" _role="${3:-primary}"
    local _args=()
    [[ -n "$_pilot" ]] && _args+=(--pilot "$_pilot")
    if [[ "$_role" == "primary" ]]; then
        # --retry-status archives records and re-bills them. Scoped to the primary:
        # applied to both judges it silently re-bought the agreement model's labels,
        # and the agreement model is the expensive one.
        [[ -n "$RETRY_STATUS" ]] && _args+=(--retry-status "$RETRY_STATUS")
    else
        # Bound the second judge to the episodes the FIRST one selected. Stratified
        # samples are deterministic but NOT nested, so the same seed with a different N
        # lands elsewhere: a primary --pilot 200 and an agreement 150 share only 77
        # episodes, and the other 73 agreement labels are paid for with nothing to
        # compare them against.
        _args+=(--restrict-to "$LABELS")
    fi
    "$PYTHON_BIN" util/taxonomy_judge.py \
        --episodes "$EPISODES" \
        --out "$OUT_DIR" \
        --codebook "$CODEBOOK" \
        --model "$_model" \
        --reasoning-effort "$REASONING_EFFORT" \
        --max-output-tokens "$MAX_OUTPUT_TOKENS" \
        --max-usd "$MAX_USD" \
        --concurrency "$CONCURRENCY" \
        "${_args[@]}" \
        $CONTINUE $RESTART $REJUDGE_STALE $ALLOW_UNPRICED $DRY_RUN
}

_step "Stage 2: judging with $MODEL${PILOT:+ (pilot of $PILOT episodes)}"
_judge "$MODEL" "$PILOT" primary || _die "stage 2 did not complete — see the statuses above. \
Transient failures are retried by re-running with --continue; nothing already paid for is \
re-billed, because raw/ is the source of truth and the labels file is rebuilt from it."

STEM="labels"; [[ -n "$PILOT" ]] && STEM="labels_pilot"
LABELS="$OUT_DIR/${STEM}__$(_slug "$MODEL").jsonl"

AGREE_ARG=()
if [[ -n "$AGREEMENT_MODEL" ]]; then
    _step "Stage 2b: second judge $AGREEMENT_MODEL over $AGREEMENT_N episodes (inter-rater agreement)"
    [[ -s "$LABELS" ]] || _die "the primary judge wrote no $LABELS to restrict the second judge to"
    _judge "$AGREEMENT_MODEL" "$AGREEMENT_N" agreement || _die "the agreement judge did not complete"
    AGREE_ARG=(--agreement-labels "$OUT_DIR/labels_pilot__$(_slug "$AGREEMENT_MODEL").jsonl")
fi

if [[ -n "$DRY_RUN" ]]; then
    _step "--dry-run: cost estimated, no API calls made, nothing removed, no report written."
    exit 0
fi

# ---------------------------------------------------------------------------
# Stage 3 — aggregate + Other gate
# ---------------------------------------------------------------------------
_step "Stage 3: aggregating (Other-rate gate enforced)"
REPORT="taxonomy"; [[ -n "$PILOT" ]] && REPORT="taxonomy_pilot"

set +e
"$PYTHON_BIN" util/taxonomy_report.py \
    --labels "$LABELS" \
    --episodes "$EPISODES" \
    --out "$OUT_DIR" \
    --codebook "$CODEBOOK" \
    $SKIP_GATE "${AGREE_ARG[@]}"
RC=$?
set -e

# The report is now ALWAYS written, so a nonzero exit means "go read it", not "there is
# nothing to read". Only an unrecognised code means the report is genuinely absent.
case "$RC" in
    0) _step "done — $OUT_DIR/${REPORT}.md" ;;
    1) echo >&2
       _die "the Other-rate gate failed — see section 0 of $OUT_DIR/${REPORT}.md, which WAS \
written for inspection. Revise $CODEBOOK into a NEW version and re-run. Labels from \
different codebooks are never pooled: each codebook gets its own raw/ dir, so a v3 run \
cannot inherit a single v2 label. Pass --skip-gate to accept a failing run." ;;
    3) echo >&2
       echo "[taxonomy] WARNING: $OUT_DIR/${REPORT}.md was written, but one or more" >&2
       echo "           sections failed to compute and are EMPTY — see its 'Degraded" >&2
       echo "           sections' table. An empty table there means NOT MEASURED." >&2
       exit 3 ;;
    *) _die "stage 3 failed with exit $RC; no report was written." ;;
esac
