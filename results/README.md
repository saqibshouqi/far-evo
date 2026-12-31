# Results

What each analysis wrote, as the shipped copy of the output folders. The numbers, collected and checked against these files,
are on the [results page](../docs/results.md); what was predicted before each run is in the
[decision records](../docs/decisions/README.md). Reports (`*.md`) are written for people; the `*.json` beside each is the
complete set of numbers, and the one the results page is generated from.

| Folder | Phase, record | Question | Start with | Made by |
|---|---|---|---|---|
| `phase2/primary/` | 2, ADR 0025 | Does a risk score rank the mistaken step above the others on tasks it never saw? | `risk-report.md` | `farevo risk` |
| `phase2/isotonic/`, `loto/`, `seed2/` | 2, ADR 0025 | Does the answer survive another calibration, leaving one task out at a time, and another seed? | `risk-report.md` | `farevo risk` with other options |
| `phase3/` | 3, ADR 0026 | Does an evolved policy beat the strongest simple strategy on tasks the search never saw? | `policy-report.md` (also `policy-results.json`, `fronts.csv`, `chosen-policies.json`) | `farevo policies` |
| `phase3/exploratory-followups.md` | 3, ADR 0026 | After the held-out result: which part of the recovery rule carries the gain? | itself | `scripts/phase3_followups.py` |
| `phase3/provenance/` | 3, ADR 0026 | The hash of every source file the 644 searches ran on, and the first analysis run's results file, kept to show that the final run reproduced every number of it | `README.txt` | |
| `v2/campaign1/` | v2, ADR 0028 | Which of eight designs repairs the failure on unseen tasks (development)? | `report.md`, `predictions.json` | `farevo evaluate2`, `farevo report2` |
| `v2/campaign2/`, `campaign2-prelim/` | v2, ADR 0028 | Does the optimiser matter? Eight search algorithms against each other (development) | `bakeoff-report.md`; `heldout/<algorithm>/` for each policy held out | `farevo bakeoff` |
| `v2/campaign3/` | v2, ADR 0028 amendment 1d | A model-based (Bayesian) comparator at a small budget (exploratory) | `bakeoff-report.md`, `predictions.md` | `farevo bakeoff` |
| `v2/measured/` | v2, ADR 0029 | What second-model checks, judges and notes really do, and the measured world | `measured-rates.md`, `predictions.md` | `farevo measure-report` |
| `v2/sensitivity/` | v2, ADR 0028 amendment 1c | Does the verdict change between the assumed and the measured world (H4)? | `sensitivity.md` | `farevo sensitivity` |
| `v2/adversary/` | v2, ADR 0028 amendment 1g | In which worlds does the frozen policy do worst (exploratory)? | `adversary.md` | `farevo adversary` |
| `v2/ablate/` | v2, ADR 0028 amendment 1i | Which settings of the frozen policy carry its gain (exploratory)? | `ablation-report.md` | `farevo ablate` |
| `v2/confirm-snapshot1/` | v2, ADR 0027, 0028 | The frozen policy on fresh runs: H1, H1b, H5, scored once | `confirm-report.md` | `SNAPSHOT=1 bash scripts/confirm_fresh.sh` |
| `v2/second-actor/` | v2, ADR 0030 | Does the evidence carry over to a second model (X1 to X6)? | `second-actor-report.md`; `confirm/` for X5 | `bash scripts/second_actor_confirm.sh` |

`v2/measured/measured-world.json` is a registered file: its SHA-256 is recorded and checked by `scripts/verify_release.py`.

## Reading a report

* **Intervals** are 95% percentile bootstrap intervals. Where runs come from the same parent run, the bootstrap resamples tasks
  and then parent runs (or whole families of runs), not single runs.
* **Held out** means whole tasks the model or the search never saw, unless a report says "fresh runs" (new runs of the same
  tasks) or "recorded runs scored as new runs of known tasks".
* **Verdict words** are fixed in advance by the record that registers the test. Registered tests use "supported", "consistent
  with", "not supported", "held", "did not hold"; exploratory analyses use none of these as a verdict.
* Several reports carry a notice saying that numbers are development data. They are not confirmations.

The page [`docs/results.md`](../docs/results.md) is regenerated with `python -I scripts/make_results_summary.py`; a test fails
when it differs from what these files give.
