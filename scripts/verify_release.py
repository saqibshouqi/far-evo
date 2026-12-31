"""Check that this repository is what its documents say it is.

    python -I scripts/verify_release.py [--stores DIR] [--strict]

Checks, in order: the code hash; the registered files (byte for byte); the freeze record and the sealed risk models; the guard
strings the confirmation scripts look for in the decision records; the testbed and demo-data manifests; the 12 task versions
against the lock file; the registration ledger (files marked identical still are); file sizes; relative links and the repository
paths named in the documents. With ``--stores DIR`` it also checks the recorded-runs databases found in DIR (SHA-256 and the
fingerprint stored inside each). Exit code 0 when nothing failed; warnings do not fail unless ``--strict`` is given.

It needs ``farevo`` (``uv sync``) and nothing else: the standard library does the rest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MAX_FILE_BYTES = (
    8 * 1024 * 1024
)  # a file this size or larger is refused (Anonymous GitHub's limits are smaller than GitHub's)
MAX_TOTAL_BYTES = 50 * 1024 * 1024
SKIP_DIRS = {
    ".git",
    ".venv",
    "__pycache__",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "regenerated",
    "demo-out",
    "dist",
    "node_modules",
}

CODE_HASH = "f4d3bea537d71e78"  # farevo_source_hash(): every .py under src/farevo
RECORDED_TREE_HASH = "db6bed429281fd6b"  # the first study's package as the databases recorded it (the subset here cannot reproduce it)
FREEZE_RECORD_SHA = "45a34502bc271e443c7a28decc192142cef0d33847698399c0a801085db61bf3"  # the sha256 field inside freeze.json
SNAPSHOT1_LIST_SHA = "ce7d48b10fe4738c9e13e934b9ac832da95ebcd05e00e284227d34f07cfa6408"  # data/v2/snapshot1-clean-runs.txt
FROZEN_STORE_SHA = "addc693738ce30d90f56f9d6e096d10b8dac4437ec8422094bbcb6af504366c2"
LOCK_SHA = "e1ba67b4f46c2097dabf93ab43cf6c6f839b7ef5d580a2b437f8c4491456d24c"

# Files written down before the analyses that use them, shipped byte for byte (docs/provenance/registration-ledger.md).
REGISTERED = {
    "data/v2/freeze/freeze.json": "988110d122145586f61a85198b59e9ae6899dd59027d223c005d3d586bf6fd11",
    "data/v2/riskmodel/risk-model.json": "b0bbde308376521cee7ef12dcb2ee93c9b211fbac7174b5be7e33e2c8b3e9c62",
    "data/v2/riskmodel/risk-models.pkl": "f644a0be7707685d4defb5a3e4c6f41d8c7e1e33d20570a0534255b69325094b",
    "results/v2/measured/measured-world.json": "873bb827c21f4e35f5a19de79e814707dc829e26cf6158ad79af5feb36e4992e",
    "results/v2/second-actor/x6b-qwen-recorded.json": "bd3e8248b3fe2963bd561089575790660f19e71911a126b6947585d1e3d7e2a0",
    "scripts/fresh_counts.py": "686ec60b0d0a3cfd2246d3bcc3d9c01e40c89c51731c399284f860ca6c3444fe",
    "scripts/natural_failure_check.py": "27c1b8544d41a47183dcd89b8951891c302a1beea4fa803b330ed3af1def4129",
    "scripts/replication_filter.py": "80c9b9d7d7b219449bdbd8eb14b5cb30a5abeba03798bc0962c9992a8318097d",
    "scripts/second_actor_counts.py": "5274ff9e6eb5a14f1a9d7144c3f01bd9e68e39765330d7c67c5dbfbcb502314c",
    "scripts/second_actor_report.py": "db672db74887946bb230f9756f8b54b621b560951960674ac2d5bd6184092e12",
    "scripts/snapshot_cut.py": "64871e4811dc8445fbd8875c87b11873c2d27b95954d1c34878a827573d395a8",
    "tests/test_second_actor_analysis.py": "4da7364568308bf24b7b346591afe31341376e2ea51fc13803fba880147acb81",
    "tests/test_second_actor_scripts.py": "a7d9f2fe2aa4562ede2e05120b699f970266f56293668741a9c6ddbaa7fff379",
    "docs/reference/task-versions.lock.json": LOCK_SHA,
}

# Result files whose SHA-256 the decision records quote right after the single analyses (value, the record that quotes it).
QUOTED = {
    "results/v2/confirm-snapshot1/confirm-results.json": (
        "d47e3509826ad07658f2ce335abb839b85c7d2528cc86ffbf58354f60fc661ab",
        "0028-far-evo-v2-protocol.md",
    ),
    "results/v2/confirm-snapshot1/confirm-report.md": (
        "1afd6981331f43d6ce24931b0ce6a179f68db6cf76ee8b626ea078ce8ddf2f58",
        "0028-far-evo-v2-protocol.md",
    ),
    "data/fresh-snapshot1/confirm.log": (
        "38957617e1e174128232b1fceb519603f34ae62873458f0c161f3070ded8fca1",
        "0028-far-evo-v2-protocol.md",
    ),
    "results/v2/second-actor/second-actor-results.json": (
        "5aea8fc045f7ccf40806eadb8357cbec7d35d34151792cd6fea33f2c521f714b",
        "0030-far-evo-second-actor.md",
    ),
    "results/v2/second-actor/second-actor-report.md": (
        "da241df907f5862fa582ed56d87fb3bce776e2465c709828069b942b5b707be7",
        "0030-far-evo-second-actor.md",
    ),
    "results/v2/second-actor/confirm/confirm-results.json": (
        "29c54feb024dba3f7514fd959064a94671ec365b29006690c9229ece642de175",
        "0030-far-evo-second-actor.md",
    ),
    "results/v2/second-actor/x6a-second-actor.json": (
        "ee4acf75cdf56fa6327a0676fc97ede426fd8d164e08a08708bb38b529ff08ec",
        "0030-far-evo-second-actor.md",
    ),
    "data/second-actor/second-actor.log": (
        "fcf5df0adb9f5001c770fba9a12a9403bf7a1d66b39b8e9abad0947c3cbc6961",
        "0030-far-evo-second-actor.md",
    ),
}

# The recorded-runs databases (docs/provenance and data/STORES.md): name, SHA-256, seed, and what they are.
STORES = {
    "farevo-frozen.sqlite": (FROZEN_STORE_SHA, 4_000_037, "the recorded runs of the first actor"),
    "fresh-final.sqlite": (
        "522ec4c3627a666d6491a4421744a089c9acecb6e30db58bdc82ad70e5412e30",
        5_000_011,
        "the fresh runs, final snapshot",
    ),
    "second-actor.sqlite": (
        "d12b968a09cb44d27ca354f8184748f094d7f73db7220323f6cd68bcb95e1cbc",
        6_000_017,
        "the second actor's runs",
    ),
}

# Repository paths that documents may name although the repository does not hold them (outputs, databases, search runs).
ABSENT_OK = re.compile(
    r"^(data/(farevo-frozen|mock|fresh-final|second-actor)\S*|data/export\S*|data/rehearsal\S*|results/rehearsal\S*|data/fresh/\S*|data/second/\S*|"
    r"data/phase3/runs\S*|data/v2/campaign\w*/runs\S*|data/v2-frozen-src\S*|data/v2/campaign\w*-?\S*/runs\S*|data/v2/rehearsal\S*|"
    r"data/phase2\S*|data/[\w.-]+\.sqlite\S*|results/phase3/runs\S*|docs/results\.md|docs/provenance/registration-ledger\.\w+)$"
)
FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.MULTILINE | re.DOTALL)
INLINE_CODE = re.compile(r"`[^`\n]*`")
LINK = re.compile(r"(?<!\!)\[[^\]\n]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$", re.MULTILINE)
PATH_MENTION = re.compile(
    r"^(?:src|tests|scripts|kaggle|testbed|demo-data|data|results|docs)/[A-Za-z0-9_./+-]+$"
)


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def ok(self, name: str, detail: str = "") -> None:
        self.rows.append(("ok", name, detail))

    def fail(self, name: str, detail: str) -> None:
        self.rows.append(("FAIL", name, detail))

    def warn(self, name: str, detail: str) -> None:
        self.rows.append(("warn", name, detail))

    def expect(self, name: str, condition: bool, detail: str) -> None:
        (self.ok if condition else self.fail)(name, detail)

    def count(self, status: str) -> int:
        return sum(1 for r in self.rows if r[0] == status)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# Files that belong to the data bundle, not to the repository (data/STORES.md): git ignores them, and so does this check, so it
# still passes after the bundle has been unpacked into data/.
PUBLISHED_SEPARATELY = re.compile(
    r"(^|/)[^/]*\.sqlite(-wal|-shm|-journal)?$|^data/(.*/)?runs/|^data/v2-frozen-src/"
)


def repo_files() -> Iterable[Path]:
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if set(rel.parts) & SKIP_DIRS or PUBLISHED_SEPARATELY.search(rel.as_posix()):
            continue
        yield p


def lines_of(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


# --------------------------------------------------------------------------------------------- the checks
def check_code(r: Report) -> None:
    try:
        from farevo.config import core_registry, farevo_source_hash  # noqa: PLC0415 - a missing install is reported, not raised
    except ImportError as exc:  # pragma: no cover - environment problem
        r.fail("code hash", f"farevo cannot be imported ({exc}); run `uv sync --extra analysis`")
        return
    got = farevo_source_hash()
    r.expect("code hash", got == CODE_HASH, f"farevo_source_hash() = {got}, registered {CODE_HASH}")
    lock_path = ROOT / "docs/reference/task-versions.lock.json"
    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    versions = core_registry().versions
    changed = sorted(t for t, v in versions.items() if locked.get(t) != v)
    r.expect(
        "task versions",
        not changed,
        f"{len(versions)} core tasks against the lock file"
        + (f"; differ: {changed}" if changed else ""),
    )


def check_registered(r: Report) -> None:
    bad = []
    for rel, digest in REGISTERED.items():
        p = ROOT / rel
        if not p.is_file():
            bad.append(f"{rel} (missing)")
        elif sha256_file(p) != digest:
            bad.append(f"{rel} (changed)")
    r.expect(
        "registered files",
        not bad,
        f"{len(REGISTERED)} files byte for byte" + (f"; wrong: {', '.join(bad)}" if bad else ""),
    )


def check_quoted(r: Report) -> None:
    bad = []
    for rel, (digest, record) in QUOTED.items():
        p = ROOT / rel
        text = (ROOT / "docs/decisions" / record).read_text(encoding="utf-8")
        if not p.is_file() or sha256_file(p) != digest:
            bad.append(f"{rel} (file differs from the hash)")
        elif digest not in text:
            bad.append(f"{rel} (hash not in {record})")
    r.expect(
        "hashes quoted in the records",
        not bad,
        f"{len(QUOTED)} result files match the SHA-256 their record quotes"
        + (f"; wrong: {bad}" if bad else ""),
    )


def check_freeze(r: Report) -> None:
    freeze = json.loads((ROOT / "data/v2/freeze/freeze.json").read_text(encoding="utf-8"))
    r.expect(
        "freeze record",
        freeze.get("sha256") == FREEZE_RECORD_SHA,
        f"record hash {str(freeze.get('sha256'))[:16]}, registered {FREEZE_RECORD_SHA[:16]}",
    )
    model = json.loads((ROOT / "data/v2/riskmodel/risk-model.json").read_text(encoding="utf-8"))
    pkl = sha256_file(ROOT / "data/v2/riskmodel/risk-models.pkl")
    r.expect(
        "sealed risk models",
        model.get("models_sha256") == pkl,
        f"risk-models.pkl {pkl[:16]}, named in risk-model.json {str(model.get('models_sha256'))[:16]}",
    )


def check_guards(r: Report) -> None:
    adr27 = (ROOT / "docs/decisions/0027-far-evo-fresh-sealed-confirmation-data.md").read_text(
        encoding="utf-8"
    )
    adr30 = (ROOT / "docs/decisions/0030-far-evo-second-actor.md").read_text(encoding="utf-8")
    listing = ROOT / "data/v2/snapshot1-clean-runs.txt"
    r.expect(
        "guard: freeze hash in ADR 0027",
        FREEZE_RECORD_SHA in adr27,
        "confirm_fresh.sh and second_actor_confirm.sh look for it there",
    )
    r.expect(
        "guard: snapshot-1 list",
        SNAPSHOT1_LIST_SHA in adr27
        and listing.is_file()
        and sha256_file(listing) == SNAPSHOT1_LIST_SHA,
        "the list of clean runs at the cut matches the hash in ADR 0027",
    )
    missing = [
        name
        for name in (
            "second_actor_confirm.sh",
            "second_actor_report.py",
            "natural_failure_check.py",
        )
        if sha256_file(ROOT / "scripts" / name) not in adr30
    ]
    r.expect(
        "guard: analysis files in ADR 0030",
        not missing,
        "the three analysis files' SHA-256 are in ADR 0030"
        + (f"; missing: {missing}" if missing else ""),
    )
    stale = [
        n
        for n in ("confirm_fresh.sh", "second_actor_confirm.sh")
        if FROZEN_STORE_SHA not in (ROOT / "scripts" / n).read_text(encoding="utf-8")
    ]
    r.expect(
        "guard: recorded-runs hash in scripts",
        not stale,
        "both pipelines check the database against the registered SHA-256"
        + (f"; missing in {stale}" if stale else ""),
    )


def check_manifests(r: Report) -> None:
    # testbed/MANIFEST.sha256: status, SHA-256 of the original, SHA-256 of the shipped file, path under src/far
    root = ROOT / "testbed/src/far"
    listed: dict[str, tuple[str, str, str]] = {}
    for line in lines_of(ROOT / "testbed/MANIFEST.sha256"):
        if not line.strip() or line.startswith("#"):
            continue
        status, original, shipped, path = line.split(None, 3)
        listed[path.strip()] = (status, original, shipped)
    bad: list[str] = []
    for path, (status, original, shipped) in listed.items():
        f = root / path
        if status == "not-shipped":
            if f.exists():
                bad.append(f"{path} (shipped but listed as not shipped)")
        elif not f.is_file():
            bad.append(f"{path} (missing)")
        else:
            digest = sha256_file(f)
            if digest != shipped or (status == "copied" and original != shipped):
                bad.append(f"{path} (changed)")
    on_disk = {
        p.relative_to(root).as_posix()
        for p in root.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    bad += [f"{p} (not in the manifest)" for p in sorted(on_disk - set(listed))]
    counts = {
        s: sum(1 for v in listed.values() if v[0] == s)
        for s in ("copied", "reduced", "not-shipped")
    }
    r.expect(
        "testbed manifest",
        not bad,
        f"{counts['copied']} copied, {counts['reduced']} reduced, {counts['not-shipped']} not shipped"
        + (f"; {bad[:5]}" if bad else ""),
    )
    # demo-data/MANIFEST.sha256: SHA-256, file name
    bad = []
    n = 0
    for line in lines_of(ROOT / "demo-data/MANIFEST.sha256"):
        if not line.strip() or line.startswith("#"):
            continue
        digest, name = line.split(None, 1)
        n += 1
        f = ROOT / "demo-data" / name.strip().lstrip("*")
        if not f.is_file() or sha256_file(f) != digest:
            bad.append(name.strip())
    r.expect(
        "demo-data manifest", not bad and n > 0, f"{n} tables" + (f"; wrong: {bad}" if bad else "")
    )


def check_catalog(r: Report) -> None:
    lock = json.loads((ROOT / "docs/reference/task-versions.lock.json").read_text(encoding="utf-8"))
    text = (ROOT / "docs/reference/task-catalog.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| \[`(\w+)`\]\(#\w+\) \|.*\| `([0-9a-f]{12})` \|$", text, re.MULTILINE)
    wrong = [f"{task} {version}" for task, version in rows if lock.get(task) != version]
    r.expect(
        "task catalogue",
        bool(rows) and not wrong,
        f"{len(rows)} task versions in docs/reference/task-catalog.md equal the lock file"
        + (f"; differ: {wrong}" if wrong else ""),
    )


def check_stores_doc(r: Report) -> None:
    text = (ROOT / "data/STORES.md").read_text(encoding="utf-8")
    missing = [
        name for name, (digest, _, _) in STORES.items() if digest not in text or name not in text
    ]
    r.expect(
        "data/STORES.md",
        not missing,
        "names the three databases with the SHA-256 the records quote"
        + (f"; missing: {missing}" if missing else ""),
    )
    if "is added here once the bundle is uploaded" in " ".join(text.replace(">", " ").split()):
        r.warn(
            "data link",
            "data/STORES.md has no download link yet (add it once the data bundle is uploaded)",
        )


def check_ledger(r: Report, strict: bool) -> None:
    path = ROOT / "docs/provenance/registration-ledger.json"
    if not path.is_file():
        r.fail("ledger", "docs/provenance/registration-ledger.json is missing")
        return
    ledger = json.loads(path.read_text(encoding="utf-8"))
    changed_identical: list[str] = []
    changed_edited: list[str] = []
    n_identical = n_edited = 0
    for f in ledger["files"]:
        p = ROOT / f["release_path"]
        if f["status"] == "identical":
            n_identical += 1
            if not p.is_file() or sha256_file(p) != f["original_sha256"]:
                changed_identical.append(f["release_path"])
        elif f["status"] == "edited":
            n_edited += 1
            if not p.is_file() or sha256_file(p) != f["release_sha256"]:
                changed_edited.append(f["release_path"])
    r.expect(
        "ledger: identical files",
        not changed_identical,
        f"{n_identical} files still byte-identical to the study's originals"
        + (f"; changed: {changed_identical[:5]}" if changed_identical else ""),
    )
    if changed_edited:
        (r.fail if strict else r.warn)(
            "ledger: edited files",
            f"{len(changed_edited)} of {n_edited} edited files differ from the release: {changed_edited[:5]}",
        )
    else:
        r.ok("ledger: edited files", f"{n_edited} edited files are as released")


def check_sizes(r: Report) -> None:
    big = []
    total = 0
    for p in repo_files():
        size = p.stat().st_size
        total += size
        if size >= MAX_FILE_BYTES:
            big.append(f"{p.relative_to(ROOT).as_posix()} ({size / 1e6:.1f} MB)")
    r.expect(
        "file sizes",
        not big,
        f"no file of {MAX_FILE_BYTES // 2**20} MB or more" + (f"; too big: {big}" if big else ""),
    )
    r.expect(
        "repository size",
        total < MAX_TOTAL_BYTES,
        f"{total / 1e6:.1f} MB (limit {MAX_TOTAL_BYTES // 2**20} MB)",
    )


def github_slug(heading: str, seen: dict[str, int]) -> str:
    text = re.sub(r"`([^`]*)`", r"\1", heading)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text).replace("*", "").replace("_", "_")
    slug = re.sub(r"[^\w\- ]", "", text.lower()).strip().replace(" ", "-")
    n = seen.get(slug, 0)
    seen[slug] = n + 1
    return slug if n == 0 else f"{slug}-{n}"


def anchors_of(path: Path, cache: dict[Path, set[str]]) -> set[str]:
    if path not in cache:
        text = FENCE.sub("", path.read_text(encoding="utf-8"))
        seen: dict[str, int] = {}
        cache[path] = {github_slug(m.group(2), seen) for m in HEADING.finditer(text)}
    return cache[path]


def check_documents(r: Report) -> None:
    md_files = [p for p in repo_files() if p.suffix == ".md"]
    cache: dict[Path, set[str]] = {}
    broken: list[str] = []
    n_links = 0
    for md in md_files:
        text = INLINE_CODE.sub("", FENCE.sub("", md.read_text(encoding="utf-8")))
        for target in LINK.findall(text):
            if re.match(r"^(https?:|mailto:|ftp:)", target):
                continue
            n_links += 1
            raw, _, fragment = target.partition("#")
            dest = md if not raw else (md.parent / unquote(raw)).resolve()
            where = f"{md.relative_to(ROOT).as_posix()} -> {target}"
            if not dest.exists():
                broken.append(where)
            elif (
                fragment
                and dest.suffix == ".md"
                and fragment.lower() not in anchors_of(dest, cache)
            ):
                broken.append(where + " (no such heading)")
    r.expect(
        "markdown links",
        not broken,
        f"{n_links} relative links resolve" + (f"; broken: {broken[:8]}" if broken else ""),
    )

    missing: list[str] = []
    n_paths = 0
    for md in md_files:
        rel = md.relative_to(ROOT).as_posix()
        if re.match(r"docs/decisions/00", rel) or rel.startswith("docs/provenance/"):
            continue  # the records keep the paths they were written with; the provenance pages name files that are not here
        text = FENCE.sub("", md.read_text(encoding="utf-8"))
        for span in re.findall(r"`([^`\n]+)`", text):
            token = span.strip().rstrip(".,;:)")
            if not PATH_MENTION.match(token) or any(c in token for c in "*<>{}$"):
                continue
            n_paths += 1
            if (
                not (ROOT / token).exists()
                and not (md.parent / token).exists()
                and not ABSENT_OK.match(token)
            ):
                missing.append(f"{rel}: {token}")
    r.expect(
        "documented paths",
        not missing,
        f"{n_paths} repository paths named in the documents exist"
        + (f"; missing: {sorted(set(missing))[:8]}" if missing else ""),
    )


def check_stores(r: Report, directory: Path) -> None:
    lock = json.loads((ROOT / "docs/reference/task-versions.lock.json").read_text(encoding="utf-8"))
    for name, (digest, seed, what) in STORES.items():
        path = directory / name
        if not path.is_file():
            r.warn(f"store {name}", f"not found in {directory} ({what})")
            continue
        got = sha256_file(path)
        if got != digest:
            r.fail(f"store {name}", f"SHA-256 {got[:16]}, expected {digest[:16]}")
            continue
        try:
            db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
            fp = json.loads(
                dict(db.execute("select key, value from meta").fetchall())["fingerprint"]
            )
            db.close()
        except (sqlite3.Error, KeyError, ValueError) as exc:
            r.fail(f"store {name}", f"cannot read its fingerprint: {exc}")
            continue
        wrong = [t for t, v in fp.get("task_versions", {}).items() if lock.get(t) != v]
        ok = fp.get("far_tree_hash") == RECORDED_TREE_HASH and fp.get("seed") == seed and not wrong
        r.expect(
            f"store {name}",
            ok,
            f"{what}: SHA-256 matches; seed {fp.get('seed')}, study-1 tree {fp.get('far_tree_hash')}, {len(fp.get('task_versions', {}))} task versions"
            + (f"; differ: {wrong}" if wrong else ""),
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0] if __doc__ else None)
    ap.add_argument(
        "--stores",
        type=Path,
        help="a folder holding the recorded-runs databases (see data/STORES.md)",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="fail, not warn, when an edited file differs from the release",
    )
    args = ap.parse_args(argv)

    r = Report()
    for check in (
        check_code,
        check_registered,
        check_quoted,
        check_freeze,
        check_guards,
        check_manifests,
        check_catalog,
        check_stores_doc,
    ):
        check(r)
    check_ledger(r, args.strict)
    check_sizes(r)
    check_documents(r)
    if args.stores:
        check_stores(r, args.stores)

    width = max(len(name) for _, name, _ in r.rows)
    for status, name, detail in r.rows:
        print(f"{status:4}  {name:<{width}}  {detail}")
    failed, warned = r.count("FAIL"), r.count("warn")
    print(f"\n{r.count('ok')} checks passed, {failed} failed, {warned} warnings")
    return 1 if failed or (args.strict and warned) else 0


if __name__ == "__main__":
    sys.exit(main())
