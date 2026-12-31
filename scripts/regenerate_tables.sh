#!/usr/bin/env bash
# Rebuild the step, outcome and write-aware tables from the recorded-runs database and compare them with the copies in data/.
#
#   bash scripts/regenerate_tables.sh STORE [OUT]
#
# STORE  data/farevo-frozen.sqlite, the recorded runs of the first actor. It is not in the repository (see data/STORES.md).
#        It is only read.
# OUT    where the tables are written (default regenerated/). The shipped files are never overwritten.
#
# Exit code 0 when every rebuilt file is byte-identical to the shipped one, 1 when one differs, 2 when STORE is missing.
# PY and FAREVO may be set in the environment (default: the repository's .venv).
set -euo pipefail
cd "$(dirname "$0")/.."   # the repository root

STORE="${1:?usage: bash scripts/regenerate_tables.sh STORE [OUT]}"
OUT="${2:-regenerated}"
if [ -d .venv/Scripts ]; then BIN=.venv/Scripts; EXE=.exe; else BIN=.venv/bin; EXE=; fi
FAREVO="${FAREVO:-$BIN/farevo$EXE}"

[ -f "$STORE" ] || { echo "no such file: $STORE (the database is not in the repository: see data/STORES.md)"; exit 2; }
mkdir -p "$OUT"

"$FAREVO" steps --store "$STORE" --out "$OUT/steps.csv"
"$FAREVO" outcomes --store "$STORE" --out "$OUT/outcomes.csv"
"$FAREVO" reread-aware --store "$STORE" --out "$OUT/reread-aware.csv" --links "$OUT/reread-links.json"

status=0
for pair in "steps.csv:data/final/steps.csv" "outcomes.csv:data/final/outcomes.csv" \
            "reread-aware.csv:data/v2/reread-aware.csv" "reread-links.json:data/v2/reread-links.json"; do
  new="$OUT/${pair%%:*}"
  old="${pair##*:}"
  if cmp -s "$new" "$old"; then
    echo "identical   $old"
  else
    echo "DIFFERENT   $old   (rebuilt copy: $new)"
    status=1
  fi
done
exit $status
