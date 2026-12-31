#!/usr/bin/env bash
# The confirmation on fresh runs in one go: step tables, outcomes, write-aware re-read verdicts, sealed risk scores, then the
# registered test (H1, H1b, H5).
#
#   [SNAPSHOT=1|2|replication] bash scripts/confirm_fresh.sh FRESH_STORE [FREEZE_FILE]
#
# FRESH_STORE   the farevo.sqlite that the sealed-data Kaggle sessions produced (ADR 0027). It is copied, never written.
# FREEZE_FILE   the sealed policy record (default data/v2/freeze/freeze.json).
#
# It refuses to start unless the freeze file's SHA-256 is already written in ADR 0027's freeze record: the policy must be frozen
# and recorded before any fresh run is scored. Set REHEARSAL=1 to test the plumbing with the recorded runs standing in for
# fresh ones: the ADR check is skipped, everything is written under data/rehearsal-fresh/ and results/rehearsal-fresh/, and none of
# it is a result.
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root

FRESH="${1:?usage: bash scripts/confirm_fresh.sh FRESH_STORE [FREEZE_FILE]}"
FREEZE="${2:-data/v2/freeze/freeze.json}"
# The tools of the project environment (made by `uv sync --extra analysis`). Set PY= and FAREVO= to use others.
if [ -d .venv/Scripts ]; then BIN=.venv/Scripts; EXE=.exe; else BIN=.venv/bin; EXE=; fi
PY="${PY:-$BIN/python$EXE}"
FAREVO="${FAREVO:-$BIN/farevo$EXE}"
ADR=docs/decisions/0027-far-evo-fresh-sealed-confirmation-data.md
FROZEN=data/farevo-frozen.sqlite   # not in the repository: see data/STORES.md
FROZEN_SHA=addc693738ce30d90f56f9d6e096d10b8dac4437ec8422094bbcb6af504366c2

# SNAPSHOT names the cut of the fresh chain that is being analysed (ADR 0027, amendment 1): 1 = every session that ended before
# the first cut, 2 = every session that ended before the second cut (it contains snapshot 1), "replication" = the parents that
# were not in snapshot 1. Each gets its own folders, and a snapshot is analysed once: a second run on the same one is refused
# unless ALLOW_RERUN=1 (for the disclosed bug-fix rerun of amendment 1).
# SNAPSHOT=replication is run on the snapshot-2 store; it drops every row rooted at a clean run that scripts/snapshot_cut.py listed
# at snapshot 1's cut (SNAPSHOT1_RUNS, default data/v2/snapshot1-clean-runs.txt), whose SHA-256 must already be in ADR 0027.
SNAPSHOT="${SNAPSHOT:-}"
if [ "${REHEARSAL:-0}" = "1" ]; then
  WORK=data/rehearsal-fresh
  OUT=results/rehearsal-fresh
elif [ -n "$SNAPSHOT" ]; then
  case "$SNAPSHOT" in 1|2|replication) ;; *) echo "SNAPSHOT must be 1, 2 or replication"; exit 2 ;; esac
  WORK="data/fresh-snapshot$SNAPSHOT"
  OUT="results/v2/confirm-snapshot$SNAPSHOT"
else
  WORK=data/fresh
  OUT=results/v2/confirm
fi
if [ "${REHEARSAL:-0}" != "1" ] && [ -e "$OUT/confirm-results.json" ] && [ "${ALLOW_RERUN:-0}" != "1" ]; then
  echo "$OUT/confirm-results.json exists: this analysis has already been run once. Set ALLOW_RERUN=1 only for the disclosed bug-fix rerun."
  exit 6
fi
mkdir -p "$WORK" "$OUT"
LOG="$WORK/confirm.log"
stamp() { echo "[$(date '+%a %d %b %H:%M:%S')] $*" | tee -a "$LOG"; }
step() { stamp "START $*"; if "$@" >> "$LOG" 2>&1; then stamp "END ok"; else stamp "FAILED, see the lines above in $LOG"; exit 5; fi; }

[ -f "$FRESH" ] || { echo "no such store: $FRESH"; exit 2; }
[ -f "$FREEZE" ] || { echo "no such freeze file: $FREEZE"; exit 2; }

# 0. the guards
FREEZE_SHA=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['sha256'])" "$FREEZE")
if [ "${REHEARSAL:-0}" != "1" ]; then
  if ! grep -q "$FREEZE_SHA" "$ADR"; then
    echo "ADR 0027's freeze record does not contain $FREEZE_SHA."
    echo "Write the freeze record (date and time, code hash, freeze-file hash, risk-model hash, rule's ADR) first."
    exit 3
  fi
fi
if [ "$SNAPSHOT" = "replication" ]; then
  LIST="${SNAPSHOT1_RUNS:-data/v2/snapshot1-clean-runs.txt}"
  [ -f "$LIST" ] || { echo "no list of snapshot 1's clean runs: $LIST (scripts/snapshot_cut.py writes it at the cut)"; exit 2; }
  LIST_SHA=$(sha256sum "$LIST" | cut -c1-64)
  if [ "${REHEARSAL:-0}" != "1" ]; then
    if ! grep -q "$LIST_SHA" "$ADR"; then
      echo "ADR 0027 does not contain the hash of the snapshot-1 list ($LIST_SHA): write the snapshot-1 note first."
      exit 3
    fi
    stamp "snapshot-1 list $LIST sha256 $LIST_SHA is recorded in ADR 0027"
  fi
fi
[ -f "$FROZEN" ] || { echo "no such file: $FROZEN (the recorded runs; download it as described in data/STORES.md)"; exit 2; }
ACTUAL=$(sha256sum "$FROZEN" | cut -c1-64)
[ "$ACTUAL" = "$FROZEN_SHA" ] || { echo "the frozen data file changed: $ACTUAL"; exit 4; }
MODELS_SHA=$("$PY" -I -c "import json; print(json.load(open('data/v2/riskmodel/risk-model.json', encoding='utf-8'))['models_sha256'])")
stamp "freeze file $FREEZE sha256 $FREEZE_SHA; sealed models sha256 $MODELS_SHA; frozen data checks out"

# 1. a private copy of the fresh store, with its checksum (a copy of a read-only file is read-only: clear an earlier copy first)
if ! rm -f "$WORK/fresh.sqlite" 2>/dev/null; then chmod u+w "$WORK/fresh.sqlite" && rm -f "$WORK/fresh.sqlite"; fi
cp "$FRESH" "$WORK/fresh.sqlite"
chmod u+w "$WORK/fresh.sqlite" 2>/dev/null || true
stamp "fresh store copied: $(sha256sum "$WORK/fresh.sqlite" | cut -c1-64)"

# 2. the same tables the recorded runs have
step "$FAREVO" steps --store "$WORK/fresh.sqlite" --out "$WORK/steps.csv"
step "$FAREVO" outcomes --store "$WORK/fresh.sqlite" --out "$WORK/outcomes.csv"
step "$FAREVO" reread-aware --store "$WORK/fresh.sqlite" --links-from data/v2/reread-links.json --out "$WORK/reread-aware.csv"

# 2b. the replication part keeps only the parents that were not in snapshot 1
if [ "$SNAPSHOT" = "replication" ]; then
  step "$PY" -I scripts/replication_filter.py --store "$WORK/fresh.sqlite" --exclude "$LIST" \
    --steps "$WORK/steps.csv" --outcomes "$WORK/outcomes.csv" --aware "$WORK/reread-aware.csv"
fi

# 3. risk scores from the sealed models (nothing is refitted)
step "$FAREVO" risk-apply --train-steps data/final/steps.csv --steps "$WORK/steps.csv" --out "$WORK/risk" \
  --models-file data/v2/riskmodel/risk-models.pkl --models-sha256 "$MODELS_SHA"

# 4. the registered test
step "$FAREVO" confirm --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" --steps "$WORK/steps.csv" \
  --scores "$WORK/risk/risk-scores.csv" --outcomes "$WORK/outcomes.csv" --aware "$WORK/reread-aware.csv" \
  --risk-results "$WORK/risk/risk-results.json" --out "$OUT"

stamp "done: see $OUT/confirm-report.md"
