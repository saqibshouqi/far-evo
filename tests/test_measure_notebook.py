"""The measurement notebook's own logic, run offline: the commands it issues, in what order, with what time budgets, and
what it does when a model will not start. The shell, the clock and the GPU servers are faked."""

from __future__ import annotations

import ast
import json
import re
import sqlite3
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest

EVO = Path(__file__).resolve().parents[1]
NOTEBOOK = EVO / "kaggle" / "farevo_measure.ipynb"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
GRANITE = "ibm-granite/granite-3.3-8b-instruct"


def cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


def test_every_code_cell_parses_and_carries_no_output() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell["outputs"] == [] and cell["execution_count"] is None
    assert (
        notebook["metadata"]["kaggle"]["isGpuEnabled"]
        and notebook["metadata"]["kaggle"]["isInternetEnabled"]
    )


class Kaggle:
    """A pretend Kaggle machine: the folders the notebook looks in, and a shell that records what it is asked."""

    def __init__(
        self, root: Path, *, broken: Iterable[str] = (), unreadable: Iterable[str] = ()
    ) -> None:
        self.root = root
        self.commands: list[list[str]] = []
        self.broken = set(broken)  # models whose server will not start
        self.unreadable = set(unreadable)  # models whose replies cannot be read
        bundle = root / "input" / "farevo-bundle-4"
        (bundle / "evo").mkdir(parents=True)
        (bundle / "manifest.json").write_text(
            json.dumps({"farevo_hash": "abc123"}), encoding="utf-8"
        )
        frozen = root / "input" / "farevo-frozen"
        frozen.mkdir(parents=True)
        db = sqlite3.connect(frozen / "farevo-frozen.sqlite")
        db.execute("create table meta (key text primary key, value text)")
        db.execute("insert into meta values ('model_revision', ?)", (REVISION,))
        db.commit()
        db.close()
        (root / "working").mkdir()

    def source(self, text: str) -> str:
        root = (
            self.root.as_posix()
        )  # forward slashes, so the path is safe inside a string literal on Windows
        targets = {
            "/kaggle/input": f"{root}/input",
            "/kaggle/working": f"{root}/working",
            "/tmp/": f"{root}/tmp/",
        }
        # One pass over the text: the folder the test runs in can itself lie under /tmp/ (on Linux it does),
        # and a path that has just been rewritten must not be rewritten again.
        return re.sub("|".join(map(re.escape, targets)), lambda m: targets[m.group(0)], text)

    def shell(self, command: list[str], check: bool = True, env: Any = None) -> int:
        self.commands.append(command)
        if "serve" in command and any(m in command for m in self.broken):
            if check:
                raise RuntimeError("command failed with exit code 1")
            return 1
        if "measure" in command and "--stage" in command and "--check-only" not in command:
            stage, model = (
                command[command.index("--stage") + 1],
                command[command.index("--model") + 1],
            )
            out = Path(command[command.index("--out") + 1])
            out.mkdir(parents=True, exist_ok=True)
            reply = None if model in self.unreadable else False
            record = {"kind": stage, "run_id": "r", "step": 0, "mistake": reply}
            with (out / f"{stage}-{model.replace('/', '_')}.jsonl").open(
                "a", encoding="utf-8"
            ) as file:
                for i in range(5):
                    file.write(json.dumps({**record, "step": i}) + "\n")
        return 0

    def run(
        self, monkeypatch: pytest.MonkeyPatch, minutes: int = 540, **settings: Any
    ) -> dict[str, Any]:
        monkeypatch.setattr(time, "sleep", lambda _: None)
        code = [self.source(c) for c in cells()]
        namespace: dict[str, Any] = {}
        exec(code[0], namespace)  # settings
        namespace["SESSION_MINUTES"] = minutes
        namespace["FROZEN_SHA256"] = _sha256(
            next((self.root / "input" / "farevo-frozen").glob("*.sqlite"))
        )
        namespace.update(settings)
        exec(code[1], namespace)  # looks for the bundle and the frozen file, checks them
        namespace["sh"] = self.shell
        for source in code[2:]:  # environments, helpers, the run, the report
            exec(source, namespace)
        return namespace

    def named(self, *words: str) -> list[list[str]]:
        return [c for c in self.commands if all(w in c for w in words)]


def _sha256(path: Path) -> str:
    import hashlib  # noqa: PLC0415

    return hashlib.sha256(path.read_bytes()).hexdigest()


def flag(command: list[str], name: str) -> str:
    return command[command.index(name) + 1]


def test_a_full_session_runs_each_stage_in_order_and_budgets_the_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path)
    namespace = kaggle.run(monkeypatch)
    assert namespace["SECOND"] == GRANITE
    stages = [
        (flag(c, "--stage"), flag(c, "--model"), "--check-only" in c)
        for c in kaggle.named("measure")
    ]
    assert stages == [
        ("verify", GRANITE, False),  # the trial that checks the model answers in the expected form
        ("verify", GRANITE, False),
        ("judge", GRANITE, False),
        (
            "hint",
            "Qwen/Qwen3-8B",
            True,
        ),  # every restart is checked against the store before any GPU time is used
        ("judge", "Qwen/Qwen3-8B", False),
        ("hint", "Qwen/Qwen3-8B", False),
    ]
    serves = kaggle.named("serve")
    assert [flag(c, "--model") for c in serves] == [GRANITE, "Qwen/Qwen3-8B"]
    assert flag(serves[0], "--revision") == "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b"
    assert (
        flag(serves[1], "--revision") == REVISION and flag(serves[1], "--max-model-len") == "32768"
    )
    verify = kaggle.named("--stage", "verify")[1]
    assert int(flag(verify, "--minutes")) <= 120 and "--limit" not in verify
    notes = kaggle.named("--stage", "hint")[1]
    assert "--thinking" in notes and flag(notes, "--levels") == "L2" and "L1" in notes
    assert (
        100 < int(flag(notes, "--minutes")) < 540
    )  # what is left after the other stages, less the time to finish
    assert all(
        flag(c, "--expect-sha256") == namespace["FROZEN_SHA256"] for c in kaggle.named("measure")
    )
    stops = [i for i, c in enumerate(kaggle.commands) if "stop" in c]
    assert (
        len(stops) >= 3 and kaggle.commands.index(serves[1]) > stops[0]
    )  # the first server is gone before the next
    settings = list((tmp_path / "working" / "measured").glob("settings-*.json"))
    assert len(settings) == 1 and json.loads(settings[0].read_text())["second_model"] == GRANITE


def test_the_next_second_model_is_tried_when_the_first_will_not_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path, broken={GRANITE})
    namespace = kaggle.run(monkeypatch)
    assert namespace["SECOND"] == "mistralai/Mistral-7B-Instruct-v0.3"
    assert [flag(c, "--model") for c in kaggle.named("serve")][:2] == [
        GRANITE,
        "mistralai/Mistral-7B-Instruct-v0.3",
    ]


def test_a_second_model_whose_replies_cannot_be_read_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path, unreadable={GRANITE})
    namespace = kaggle.run(monkeypatch)
    assert namespace["SECOND"] == "mistralai/Mistral-7B-Instruct-v0.3"
    assert not kaggle.named(
        "--stage", "judge", GRANITE
    )  # no stage ran with the rejected model beyond its trial


def test_when_no_second_model_works_the_agent_stages_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path, broken={GRANITE, "mistralai/Mistral-7B-Instruct-v0.3"})
    namespace = kaggle.run(monkeypatch)
    assert namespace["SECOND"] is None
    assert [flag(c, "--stage") for c in kaggle.named("measure")] == ["hint", "judge", "hint"]


def test_a_short_session_skips_the_second_model_and_shortens_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path)
    kaggle.run(monkeypatch, minutes=80)
    assert [flag(c, "--model") for c in kaggle.named("serve")] == [
        "Qwen/Qwen3-8B"
    ]  # 80 minutes cannot fit a second one
    judge, notes = kaggle.named("--stage", "judge")[0], kaggle.named("--stage", "hint")[1]
    assert int(flag(judge, "--minutes")) <= 20 and int(flag(notes, "--minutes")) <= 30


def test_a_session_that_is_too_short_serves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path)
    kaggle.run(monkeypatch, minutes=50)
    assert not kaggle.named("serve") and not kaggle.named(
        "measure"
    )  # no GPU time is started that cannot finish


def test_a_trial_limits_every_stage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    kaggle = Kaggle(tmp_path)
    kaggle.run(monkeypatch, TRIAL=True)
    runs = [c for c in kaggle.named("measure") if "--check-only" not in c]
    assert runs and all(flag(c, "--limit") in {"20", "40"} for c in runs)


def test_a_file_that_is_not_the_frozen_one_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    code = [kaggle.source(c) for c in cells()]
    namespace: dict[str, Any] = {}
    exec(code[0], namespace)
    with pytest.raises(AssertionError, match="not the frozen file"):
        exec(code[1], namespace)  # the real checksum does not match this stand-in


def test_a_store_made_with_another_model_commit_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kaggle = Kaggle(tmp_path)
    code = [kaggle.source(c) for c in cells()]
    namespace: dict[str, Any] = {}
    exec(code[0], namespace)
    namespace["FROZEN_SHA256"] = _sha256(
        next((tmp_path / "input" / "farevo-frozen").glob("*.sqlite"))
    )
    namespace["ACTOR_REVISION"] = "0" * 40
    with pytest.raises(AssertionError, match="another model commit"):
        exec(code[1], namespace)
