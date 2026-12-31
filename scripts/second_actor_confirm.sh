#!/usr/bin/env bash
# The single analysis of the second actor's collection (ADR 0030, section 6 and its amendments), in one go: step tables, outcomes,
# write-aware re-read verdicts, sealed risk scores, the frozen policy's numbers on these runs (X5), the natural-failure check (X6)
# and the report (X1 to X6).
#
#   [REHEARSAL=1] bash scripts/second_actor_confirm.sh SECOND_ACTOR_STORE [FREEZE_FILE]
#
# SECOND_ACTOR_STORE  the farevo.sqlite that the second actor's Kaggle sessions produced (seed 6,000,017). It is copied, never written.
# FREEZE_FILE         the sealed policy record (default data/v2/freeze/freeze.json).
#
# It refuses to start unless ADR 0030 already holds the SHA-256 of the three analysis files (this script, second_actor_report.py,
# natural_failure_check.py) and ADR 0027 holds the freeze file's: the analysis is fixed and written down before any second-actor
# run is scored. It runs once: a second run is refused unless ALLOW_RERUN=1 (for a disclosed bug-fix rerun). The two analyses that
# may fail on a small store (X5 and X6) are soft steps: a failure is logged, the report says "not computed" and the rest goes on.
#
# Set REHEARSAL=1 to test the plumbing with the recorded Qwen runs standing in for the second actor's: the ADR checks and the seed
# check are skipped, everything is written under data/rehearsal-second-actor/ and results/rehearsal-second-actor/, and none of it
# is a result.
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root

STORE="${1:?usage: bash scripts/second_actor_confirm.sh SECOND_ACTOR_STORE [FREEZE_FILE]}"
FREEZE="${2:-data/v2/freeze/freeze.json}"
# The tools of the project environment (made by `uv sync --extra analysis`). Set PY= and FAREVO= to use others.
if [ -d .venv/Scripts ]; then BIN=.venv/Scripts; EXE=.exe; else BIN=.venv/bin; EXE=; fi
PY="${PY:-$BIN/python$EXE}"
FAREVO="${FAREVO:-$BIN/farevo$EXE}"
ADR27=docs/decisions/0027-far-evo-fresh-sealed-confirmation-data.md
ADR30=docs/decisions/0030-far-evo-second-actor.md
FROZEN=data/farevo-frozen.sqlite   # not in the repository: see data/STORES.md
FROZEN_SHA=addc693738ce30d90f56f9d6e096d10b8dac4437ec8422094bbcb6af504366c2
SEED=6000017
X6B=results/v2/second-actor/x6b-qwen-recorded.json   # the recorded Qwen runs' natural-failure check, run and registered before

[ -f "$STORE" ] || { echo "no such store: $STORE"; exit 2; }
[ -f "$FREEZE" ] || { echo "no such freeze file: $FREEZE"; exit 2; }
[ -f "$X6B" ] || { echo "no such file: $X6B (the recorded Qwen runs' natural-failure check)"; exit 2; }

if [ "${REHEARSAL:-0}" = "1" ]; then
  WORK=data/rehearsal-second-actor
  OUT=results/rehearsal-second-actor
else
  WORK=data/second-actor
  OUT=results/v2/second-actor
fi
if [ "${REHEARSAL:-0}" != "1" ] && [ -e "$OUT/second-actor-results.json" ] && [ "${ALLOW_RERUN:-0}" != "1" ]; then
  echo "$OUT/second-actor-results.json exists: this analysis has already been run once. Set ALLOW_RERUN=1 only for the disclosed bug-fix rerun."
  exit 6
fi
LOG="$WORK/second-actor.log"
stamp() { echo "[$(date '+%a %d %b %H:%M:%S')] $*" | tee -a "$LOG"; }
step() { stamp "START $*"; if "$@" >> "$LOG" 2>&1; then stamp "END ok"; else stamp "FAILED, see the lines above in $LOG"; exit 5; fi; }
soft() { stamp "START $*"; if "$@" >> "$LOG" 2>&1; then stamp "END ok"; else stamp "FAILED (soft step: the report will say 'not computed'), see $LOG"; fi; }

# 0. the guards
FREEZE_SHA=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['sha256'])" "$FREEZE")
if [ "${REHEARSAL:-0}" != "1" ]; then
  if ! grep -q "$FREEZE_SHA" "$ADR27"; then
    echo "ADR 0027's freeze record does not contain $FREEZE_SHA."
    exit 3
  fi
  for f in scripts/second_actor_confirm.sh scripts/second_actor_report.py scripts/natural_failure_check.py; do
    h=$(sha256sum "$f" | cut -c1-64)
    if ! grep -q "$h" "$ADR30"; then
      echo "ADR 0030 does not contain the SHA-256 of $f ($h): write the amendment that fixes the analysis scripts first."
      exit 3
    fi
  done
  FOUND=$("$PY" -I -c "
import json, sqlite3, sys
db = sqlite3.connect('file:' + sys.argv[1] + '?mode=ro', uri=True)
fp = json.loads(dict(db.execute('select key, value from meta').fetchall())['fingerprint'])
print(fp.get('seed'))
" "$STORE")
  [ "$FOUND" = "$SEED" ] || { echo "the store's seed is $FOUND, not $SEED: this is not the second actor's store"; exit 4; }
fi
[ -f "$FROZEN" ] || { echo "no such file: $FROZEN (the recorded Qwen runs; download it as described in data/STORES.md)"; exit 2; }
ACTUAL=$(sha256sum "$FROZEN" | cut -c1-64)
[ "$ACTUAL" = "$FROZEN_SHA" ] || { echo "the frozen data file changed: $ACTUAL"; exit 4; }
MODELS_SHA=$("$PY" -I -c "import json; print(json.load(open('data/v2/riskmodel/risk-model.json', encoding='utf-8'))['models_sha256'])")
mkdir -p "$WORK" "$OUT"
if [ "${REHEARSAL:-0}" = "1" ]; then
  for d in "$WORK" "$OUT"; do
    echo "These files are a rehearsal of the pipeline (the recorded Qwen runs stand in for the second actor's). They test the plumbing only. None of the numbers in them is a result and none may be quoted." > "$d/NOT-RESULTS.txt"
  done
fi
stamp "freeze file $FREEZE sha256 $FREEZE_SHA; sealed models sha256 $MODELS_SHA; frozen data checks out"
for f in scripts/second_actor_confirm.sh scripts/second_actor_report.py scripts/natural_failure_check.py; do
  stamp "analysis file $f sha256 $(sha256sum "$f" | cut -c1-64)"
done

# 1. a private copy of the store, with its checksum (a copy of a read-only file is read-only: clear an earlier copy first)
if ! rm -f "$WORK/second.sqlite" 2>/dev/null; then chmod u+w "$WORK/second.sqlite" && rm -f "$WORK/second.sqlite"; fi
cp "$STORE" "$WORK/second.sqlite"
chmod u+w "$WORK/second.sqlite" 2>/dev/null || true
stamp "store copied: $(sha256sum "$WORK/second.sqlite" | cut -c1-64)"

# 2. the same tables the recorded runs have
step "$FAREVO" steps --store "$WORK/second.sqlite" --out "$WORK/steps.csv"
step "$FAREVO" outcomes --store "$WORK/second.sqlite" --out "$WORK/outcomes.csv"
step "$FAREVO" reread-aware --store "$WORK/second.sqlite" --links-from data/v2/reread-links.json --out "$WORK/reread-aware.csv"

# 3. risk scores from the sealed models, trained on the Qwen data (nothing is refitted)
step "$FAREVO" risk-apply --train-steps data/final/steps.csv --steps "$WORK/steps.csv" --out "$WORK/risk" \
  --models-file data/v2/riskmodel/risk-models.pkl --models-sha256 "$MODELS_SHA"

# 4. X5: what the registered test's machinery says about the frozen policy on these runs (no verdict word is quoted)
soft "$FAREVO" confirm --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" --steps "$WORK/steps.csv" \
  --scores "$WORK/risk/risk-scores.csv" --outcomes "$WORK/outcomes.csv" --aware "$WORK/reread-aware.csv" \
  --risk-results "$WORK/risk/risk-results.json" --out "$OUT/confirm"

# 5. X6: do natural failures show in the risk score? (the recorded Qwen runs' result, X6B, was produced before)
LABEL=$("$PY" -I -c "
import json, sqlite3, sys
db = sqlite3.connect('file:' + sys.argv[1] + '?mode=ro', uri=True)
fp = json.loads(dict(db.execute('select key, value from meta').fetchall())['fingerprint'])
print(fp['actor']['model'] + (' (thinking)' if fp['actor']['thinking'] else ' (no thinking)'))
" "$WORK/second.sqlite")
soft "$PY" -I scripts/natural_failure_check.py --steps "$WORK/steps.csv" --scores "$WORK/risk/risk-scores.csv" \
  --label "$LABEL" --out "$OUT/x6a-second-actor.json"

# 6. the report: X1 to X6
X5_ARGS=()
[ -f "$OUT/confirm/confirm-results.json" ] && X5_ARGS=(--confirm "$OUT/confirm/confirm-results.json")
X6A_ARGS=()
[ -f "$OUT/x6a-second-actor.json" ] && X6A_ARGS=(--x6a "$OUT/x6a-second-actor.json")
step "$PY" -I scripts/second_actor_report.py --store "$WORK/second.sqlite" --steps "$WORK/steps.csv" \
  --scores "$WORK/risk/risk-scores.csv" --aware "$WORK/reread-aware.csv" \
  --qwen-store "$FROZEN" --qwen-steps data/final/steps.csv --qwen-aware data/v2/reread-aware.csv \
  ${X5_ARGS[@]+"${X5_ARGS[@]}"} ${X6A_ARGS[@]+"${X6A_ARGS[@]}"} --x6b "$X6B" --out "$OUT"

stamp "done: see $OUT/second-actor-report.md"
