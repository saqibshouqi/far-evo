"""The Kaggle upload holds code and nothing else, the notebook parses, and the command line works end to end."""

from __future__ import annotations

import ast
import json
import zipfile
from pathlib import Path

import build_bundle
import pytest

from farevo.cli import main
from farevo.jobs import JobKind
from farevo.store import Store

EVO = Path(__file__).resolve().parents[1]


def test_the_bundle_is_the_listed_code_and_its_manifest(tmp_path: Path) -> None:
    target = tmp_path / "bundle.zip"
    manifest = build_bundle.build(target)
    with zipfile.ZipFile(target) as bundle:
        names = set(bundle.namelist())
        stored = json.loads(bundle.read("manifest.json"))
    assert stored == manifest and names == {*stored["files"], "manifest.json"}
    # the notebooks install from the evo/ folder of the zip, which mirrors this repository
    assert {"evo/uv.lock", "evo/testbed/pyproject.toml", "evo/src/farevo/cli.py"} <= names
    assert "evo/docs/reference/task-versions.lock.json" in names
    listed = {f"{build_bundle.FOLDER}/{entry}" for entry in build_bundle.INCLUDE}
    allowed = ("evo/testbed/src/far/", "evo/src/farevo/")
    for name in names - {"manifest.json"}:
        assert name in listed or name.startswith(allowed), name
        assert "__pycache__" not in name and not Path(name).name.startswith(".env")


@pytest.mark.parametrize(
    ("name", "content"),
    [
        (".env", "X=1"),
        ("notes.txt", "key = AIza" + "B" * 35),
        ("settings.py", "token = 'hf_" + "a" * 34 + "'"),
        ("data.sqlite", ""),
    ],
)
def test_secrets_and_data_never_enter_the_bundle(tmp_path: Path, name: str, content: str) -> None:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="refusing to bundle"):
        build_bundle.checked_bytes(path)


def test_the_notebook_parses() -> None:
    notebook = json.loads((EVO / "kaggle" / "farevo_kaggle.ipynb").read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell.get("outputs", []) == []


def test_the_command_line_collects_reports_and_exports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    store = str(tmp_path / "farevo.sqlite")
    args = ["--store", store]
    mock = ["--provider", "mock-flaky-30", "--preset", "smoke", "--tasks", "library_fines"]
    assert main(["run", *args, *mock]) == 0
    assert main(["status", *args]) == 0
    assert main(["gate", *args]) == 0
    out = tmp_path / "export"
    assert main(["export", *args, "--out", str(out), "--prompts"]) == 0
    assert (out / "runs.jsonl").stat().st_size > 0
    printed = capsys.readouterr().out
    assert "Session finished" in printed and "Model gate" in printed

    # a different model cannot be mixed into the same file, and a remote server is refused
    assert main(["run", *args, "--provider", "mock-reference", "--preset", "smoke"]) == 2
    other = str(tmp_path / "other.sqlite")
    assert main(["run", "--store", other, "--base-url", "https://openrouter.ai/api/v1"]) == 2
    assert capsys.readouterr().out.count("REFUSED") == 2

    restored = tmp_path / "restored" / "farevo.sqlite"
    assert main(["restore", "--search", str(tmp_path), "--store", str(restored)]) == 0
    assert restored.exists()


def test_the_doctor_reports_a_machine_without_a_gpu(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("farevo.serving.gpus", list)
    assert main(["doctor"]) == 1
    printed = capsys.readouterr().out
    assert "PROBLEM: no GPU found" in printed and "task versions match" in printed


def test_the_model_trial_runs_clean_tasks_only_and_compares_settings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good, poor = tmp_path / "trial-good.sqlite", tmp_path / "trial-poor.sqlite"
    for store, model in ((good, "mock-reference"), (poor, "mock-flaky-30")):
        assert main(["run", "--store", str(store), "--preset", "trial", "--provider", model]) == 0
        with Store.open(store) as opened:
            assert [r.kind for r in opened.runs()] == [JobKind.CLEAN] * 36  # nothing follows
    capsys.readouterr()
    assert main(["compare", "--store", str(good), str(poor)]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[2].startswith("good ") and "12 of 12" in table[2] and "36/36" in table[2]
    assert table[3].startswith("poor ")


def test_thinking_changes_the_sampling_settings_it_has_to(tmp_path: Path) -> None:
    store = tmp_path / "think.sqlite"
    args = ["run", "--store", str(store), "--preset", "smoke", "--tasks", "library_fines"]
    assert main([*args, "--provider", "mock-reference", "--thinking"]) == 0
    with Store.open(store) as opened:
        actor = json.loads(opened.meta_get("fingerprint") or "{}")["actor"]
    assert actor["thinking"] and not actor["json_mode"]
    assert actor["temperature"] == 0.6 and actor["max_tokens"] == 4096
