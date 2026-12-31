"""Development look: how often the recorded rule check alarms on ordinary (clean-run) actions of each class, per task."""

import collections
import csv
import sys

path = sys.argv[1]
count = collections.defaultdict(lambda: [0, 0])  # (task, class) -> [actions, rule alarms]
runs = collections.defaultdict(set)
with open(path, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r["kind"] != "clean" or r["has_action"] not in ("1", "True", "true"):
            continue
        key = (r["task_id"], r["action_class"])
        count[key][0] += 1
        count[key][1] += r["rule_alarm"] in ("1", "True", "true")
        runs[r["task_id"]].add(r["run_id"])
tasks = sorted({t for t, _ in count})
classes = ["R", "C", "K", "P", "I"]
print(
    "share of ordinary actions on which the RULE check alarms (n actions per ordinary run in brackets)"
)
print(f"{'task':20s} " + " ".join(f"{c:>14s}" for c in classes))
for t in tasks:
    cells = []
    for c in classes:
        n, a = count.get((t, c), [0, 0])
        per_run = n / max(1, len(runs[t]))
        cells.append(f"{(a / n if n else float('nan')):6.1%} [{per_run:4.1f}]")
    print(f"{t:20s} " + " ".join(f"{x:>14s}" for x in cells))
