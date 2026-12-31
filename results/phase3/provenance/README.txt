What these two files are (24 Dec 2026)

launch-file-hashes.json
  The code the 644 searches ran on: the combined fingerprint (a714ae27c37cef8e, also in data/phase3/campaign.json) and the
  16-character SHA-256 of every file under src/farevo at launch. The final analysis ran on feaa919e4cacecce (in
  ../policy-results.json); only policyeval.py and policyreport.py differ between the two, and the searches do not import them.

first-run-policy-results.json
  The results file of the first analysis run (code c63ac77716b337ae), kept only to show that the final run reproduced every
  number of it; the final results are ../policy-results.json. The two differ in 39 places: new keys, the code hash, and the
  wording and verdict of predictions 2, 5 and 6 (ADR 0026, "Changes after the first real run").
