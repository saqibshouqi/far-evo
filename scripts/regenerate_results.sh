#!/usr/bin/env bash
# Re-run every analysis that needs only the tables shipped in data/ (no database, no GPU, no model) and compare each output with
# the copy shipped in data/ or results/. Nothing shipped is overwritten.
#
#   bash scripts/regenerate_results.sh [OUT]
#
# OUT   where the rebuilt files go (default regenerated/results). The run takes about eight minutes; QUICK=1 skips the three
#       variants of the phase 2 model and takes about three.
#
# What it rebuilds, in this order: the phase 2 risk model and its three variants (isotonic calibration, a second seed, leaving one
# task out at a time); the sealed risk models applied to the two sets of fresh runs; the registered confirmation on the final
# snapshot and the frozen policy's numbers on the second actor's runs; the natural-failure check; the sensitivity analysis (H4);
# the ablation; the adversary search.
#
# Exit code 0 when every file is identical, 1 when one differs. Every comparison is byte for byte except the phase 2 results
# files: they name the code hash of the day they were run (a11bffd365a38017), which is not today's; everything else in them is
# compared. PY and FAREVO may be set in the environment (default: the repository's .venv).
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root

OUT="${1:-regenerated/results}"
if [ -d .venv/Scripts ]; then BIN=.venv/Scripts; EXE=.exe; else BIN=.venv/bin; EXE=; fi
PY="${PY:-$BIN/python$EXE}"
FAREVO="${FAREVO:-$BIN/farevo$EXE}"
FREEZE=data/v2/freeze/freeze.json
SEARCH_SCORES=data/v2/crossfit/risk-scores-search.csv   # the scores the policy was searched and frozen on

FREEZE_SHA=$("$PY" -I -c "import json,sys; print(json.load(open(sys.argv[1], encoding='utf-8'))['sha256'])" "$FREEZE")
MODELS_SHA=$("$PY" -I -c "import json; print(json.load(open('data/v2/riskmodel/risk-model.json', encoding='utf-8'))['models_sha256'])")

mkdir -p "$OUT"
LOG="$OUT/run.log"
: > "$LOG"
status=0

run() {  # run LABEL COMMAND...
  echo "-- $1"; shift
  if ! "$@" >> "$LOG" 2>&1; then echo "FAILED, see $LOG"; exit 5; fi
}
same() {  # same REBUILT SHIPPED
  if cmp -s "$1" "$2"; then echo "identical   $2"; else echo "DIFFERENT   $2   (rebuilt copy: $1)"; status=1; fi
}
same_but_code_hash() {  # the same JSON apart from the code hash recorded under "setup"
  if "$PY" -I -c "
import json, sys
a, b = (json.load(open(p, encoding='utf-8')) for p in sys.argv[1:3])
for d in (a, b):
    d.get('setup', {}).pop('farevo_code_hash', None)
sys.exit(0 if a == b else 1)" "$1" "$2"; then
    echo "identical   $2   (apart from the code hash it names)"
  else
    echo "DIFFERENT   $2   (rebuilt copy: $1)"; status=1
  fi
}

# 1. phase 2: the risk model on tasks it never saw
run "risk model, phase 2 (about a minute)" "$FAREVO" risk --steps data/final/steps.csv --out "$OUT/risk-primary"
same "$OUT/risk-primary/risk-report.md" data/final/primary/risk-report.md
same "$OUT/risk-primary/risk-scores.csv" data/final/primary/risk-scores.csv
same_but_code_hash "$OUT/risk-primary/risk-results.json" results/phase2/primary/risk-results.json

# the same model under other choices (the commands of ADR 0025's robustness checks)
if [ "${QUICK:-0}" != "1" ]; then
  for variant in "isotonic:--calibration isotonic" "seed2:--seed 4000038" "loto:--folds 1,1,1,1,1,1,1,1,1,1"; do
    name="${variant%%:*}"
    options="${variant#*:}"
    # $options is split into words on purpose
    run "risk model, variant $name" "$FAREVO" risk --steps data/final/steps.csv --out "$OUT/risk-$name" $options
    same "$OUT/risk-$name/risk-report.md" "data/final/$name/risk-report.md"
    same "$OUT/risk-$name/risk-scores.csv" "data/final/$name/risk-scores.csv"
    same_but_code_hash "$OUT/risk-$name/risk-results.json" "results/phase2/$name/risk-results.json"
  done
fi

# 2. the sealed models applied to the fresh runs (nothing is refitted)
for d in fresh-snapshot1 second-actor; do
  run "sealed models applied to $d" "$FAREVO" risk-apply --train-steps data/final/steps.csv --steps "data/$d/steps.csv" \
    --out "$OUT/$d-risk" --models-file data/v2/riskmodel/risk-models.pkl --models-sha256 "$MODELS_SHA"
  for f in risk-scores.csv risk-results.json risk-report.md; do same "$OUT/$d-risk/$f" "data/$d/risk/$f"; done
done

# 3. the registered confirmation on the final snapshot (H1, H1b, H5), and the frozen policy's numbers on the second actor (X5)
run "confirmation, final snapshot (H1, H1b, H5)" "$FAREVO" confirm --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" \
  --steps data/fresh-snapshot1/steps.csv --scores "$OUT/fresh-snapshot1-risk/risk-scores.csv" \
  --outcomes data/fresh-snapshot1/outcomes.csv --aware data/fresh-snapshot1/reread-aware.csv \
  --risk-results "$OUT/fresh-snapshot1-risk/risk-results.json" --out "$OUT/confirm-snapshot1"
for f in confirm-results.json confirm-report.md; do same "$OUT/confirm-snapshot1/$f" "results/v2/confirm-snapshot1/$f"; done

run "frozen policy on the second actor (X5)" "$FAREVO" confirm --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" \
  --steps data/second-actor/steps.csv --scores "$OUT/second-actor-risk/risk-scores.csv" \
  --outcomes data/second-actor/outcomes.csv --aware data/second-actor/reread-aware.csv \
  --risk-results "$OUT/second-actor-risk/risk-results.json" --out "$OUT/second-actor-confirm"
for f in confirm-results.json confirm-report.md; do same "$OUT/second-actor-confirm/$f" "results/v2/second-actor/confirm/$f"; done

# 4. X6: do natural failures show in the risk score of the second actor's runs?
run "natural-failure check (X6)" "$PY" -I scripts/natural_failure_check.py --steps data/second-actor/steps.csv \
  --scores "$OUT/second-actor-risk/risk-scores.csv" --label "Qwen/Qwen3-14B-AWQ (thinking)" --out "$OUT/x6a-second-actor.json"
same "$OUT/x6a-second-actor.json" results/v2/second-actor/x6a-second-actor.json

# 5. H4 (sensitivity to the world the policy is judged in) and the ablation, both on the recorded runs
run "sensitivity (H4)" "$FAREVO" sensitivity --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" --steps data/final/steps.csv \
  --scores "$SEARCH_SCORES" --outcomes data/final/outcomes.csv --aware data/v2/reread-aware.csv \
  --world assumed --world measured=results/v2/measured/measured-world.json --out "$OUT/sensitivity"
for f in sensitivity.json sensitivity.md; do same "$OUT/sensitivity/$f" "results/v2/sensitivity/$f"; done

run "ablation" "$FAREVO" ablate --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" --steps data/final/steps.csv \
  --scores "$SEARCH_SCORES" --outcomes data/final/outcomes.csv --aware data/v2/reread-aware.csv --out "$OUT/ablate"
for f in ablation-results.json ablation-report.md; do same "$OUT/ablate/$f" "results/v2/ablate/$f"; done

# 6. exploratory: the worlds in which the frozen policy does worst (seeded)
run "adversary search" "$FAREVO" adversary --freeze "$FREEZE" --freeze-sha256 "$FREEZE_SHA" --steps data/final/steps.csv \
  --scores "$SEARCH_SCORES" --outcomes data/final/outcomes.csv --aware data/v2/reread-aware.csv \
  --world assumed --world measured=results/v2/measured/measured-world.json --out "$OUT/adversary"
for f in adversary.json adversary.md; do same "$OUT/adversary/$f" "results/v2/adversary/$f"; done

if [ "$status" = 0 ]; then echo "every rebuilt file matches the shipped copy"; else echo "at least one file differs: see above"; fi
exit $status
