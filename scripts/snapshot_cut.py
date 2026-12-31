"""Record the clean runs that exist in the fresh database at a snapshot's cut (ADR 0027, amendment 1).

    python -I scripts/snapshot_cut.py FRESH_STORE_COPY --out data/v2/snapshot1-clean-runs.txt

The list is what `replication_filter.py` later uses to find "the parents that were not in snapshot 1". It reads run ids, the kind
of run and the task only: no outcome, no step, no score. It prints the SHA-256 of the store and of the list, which go into the
ADR note that is written before the snapshot is opened.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean_run_ids(store: Path) -> list[str]:
    db = sqlite3.connect(f"file:{store.as_posix()}?mode=ro", uri=True)
    try:
        return sorted(r[0] for r in db.execute("select id from runs where kind = 'clean'"))
    finally:
        db.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("store", type=Path, help="a COPY of the fresh farevo.sqlite at the cut")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        print(
            f"{args.out} exists: a snapshot's list is written once. Move it away on purpose if it must be redone."
        )
        return 2
    ids = clean_run_ids(args.store)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(f"{i}\n" for i in ids), encoding="utf-8", newline="\n")
    record = {
        "store_sha256": sha256_of(args.store),
        "list_sha256": sha256_of(args.out),
        "clean_runs": len(ids),
    }
    args.out.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(f"{len(ids)} clean runs written to {args.out}")
    print(f"store sha256 {record['store_sha256']}")
    print(f"list  sha256 {record['list_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
