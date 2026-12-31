"""The second-actor notebooks (ADR 0030 and its amendment 2): each is what its builder makes, the Qwen chain's notebook is
untouched, and every command a notebook would run is one the command line accepts. Nothing here starts a model or reads a
recorded or fresh run."""

from __future__ import annotations

import ast
import json
import os
import time
import types
from pathlib import Path
from typing import Any

import make_second_actor_notebook as builder
import pytest

from farevo.cli import _parser

CHAIN_SEEDS = {4_000_037, 5_000_011}  # the frozen data's seed and the Qwen chain's
ROUND_1 = builder.TARGET
ROUND_2 = builder.TARGET_ROUND2


def _cells(target: Path = ROUND_1) -> list[dict[str, Any]]:
    notebook = json.loads(target.read_text(encoding="utf-8"))
    cells: list[dict[str, Any]] = notebook["cells"]
    return cells


def _source(index: int, target: Path = ROUND_1) -> str:
    return "".join(_cells(target)[index]["source"])


def _namespace(
    recorded: list[list[str]],
    target: Path = ROUND_1,
    work: str = "/kaggle/working",
    refuse: str | None = None,
) -> dict[str, Any]:
    """What the earlier cells define, with a ``sh`` that records the command instead of running it.

    ``refuse``: a server start whose command line holds exactly this word fails, as a vLLM that rejects an argument
    does."""

    def sh(command: list[str], check: bool = True, env: dict[str, str] | None = None) -> int:
        recorded.append([str(part) for part in command])
        if refuse and "serve" in command and refuse in command:
            raise RuntimeError("the model server exited with code 1")
        return 0

    def sleep(seconds: float) -> None:
        raise AssertionError("the model trial must not wait on a real server in this test")

    names: dict[str, Any] = {
        "FAREVO": "/tmp/env-farevo/bin/farevo",
        "VLLM_PYTHON": "/tmp/env-vllm/bin/python",
        "WORK": work,
        "STORE": f"{work}/farevo.sqlite",
        "START": time.time(),
        "os": os,
        "time": types.SimpleNamespace(time=time.time, sleep=sleep),
        "sh": sh,
    }
    exec(compile(_source(1, target), "settings", "exec"), names)
    return names


def _definitions(names: dict[str, Any], target: Path = ROUND_1) -> None:
    """The server cell up to its action: the functions only."""
    text = _source(4, target).split('\nif PRESET != "trial":')[0]
    exec(compile(text, "server", "exec"), names)


@pytest.mark.parametrize("round_number", [1, 2])
def test_the_file_is_what_the_builder_makes(round_number: int) -> None:
    target = builder.TARGETS[round_number]
    assert target.read_text(encoding="utf-8") == builder.render(round_number)


def test_the_chain_notebook_is_untouched_and_its_cells_are_copied() -> None:
    chain = json.loads(builder.SOURCE.read_text(encoding="utf-8"))
    chain_settings = "".join(chain["cells"][1]["source"])
    assert "5_000_011" in chain_settings and "Qwen/Qwen3-8B" in chain_settings
    for target in (ROUND_1, ROUND_2):
        for index in (2, 3):  # install and environments: no difference allowed
            assert _cells(target)[index] == chain["cells"][index]


@pytest.mark.parametrize("target", [ROUND_1, ROUND_2])
def test_every_code_cell_parses_and_has_no_output(target: Path) -> None:
    for cell in _cells(target):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
            assert cell.get("outputs", []) == []
    assert len({cell["id"] for cell in _cells(target)}) == len(_cells(target))


def test_the_settings_keep_the_databases_apart() -> None:
    names = _namespace([])
    assert names["PRESET"] == "trial" and names["MODEL"] == "" and names["TASKS"] == []
    assert names["SEED"] not in CHAIN_SEEDS and names["TRIAL_SEED"] not in CHAIN_SEEDS
    assert names["SEED"] != names["TRIAL_SEED"]
    candidates = names["CANDIDATES"]
    assert [c[0] for c in candidates] == ["granite-8b", "r1-llama-8b", "olmo3-7b-think"]
    assert len({c[1] for c in candidates}) == len(candidates)
    assert not any("Qwen" in c[1] for c in candidates)
    assert all(isinstance(c[2], bool) and all(isinstance(a, str) for a in c[3]) for c in candidates)
    assert (
        names["SERVER_TIMEOUT_S"] < 1800
    )  # shorter than the server's own default, so a hung model costs less


def test_round_two_has_its_own_settings_and_the_same_trial_seed() -> None:
    first = _namespace([], ROUND_1)
    names = _namespace([], ROUND_2)
    assert names["PRESET"] == "trial" and names["MODEL"] == "" and names["TASKS"] == []
    assert names["TRIAL_SEED"] == first["TRIAL_SEED"]  # every row of the table is comparable
    assert names["SEED"] == first["SEED"] and names["SEED"] not in CHAIN_SEEDS
    assert names["SERVER_TIMEOUT_S"] < 1800
    candidates = names["CANDIDATES"]
    assert [c[0] for c in candidates] == [
        "glm4-9b",
        "r1-llama-8b-raw",
        "olmo3-7b-think-r2",
        "qwen3-14b-awq",
    ]
    # the stores and logs of the two rounds can sit in one folder
    assert not {c[0] for c in candidates} & {c[0] for c in first["CANDIDATES"]}
    # another family first, the fallback (the same family as the Qwen chain) last
    assert ["Qwen" in c[1] for c in candidates] == [False, False, False, True]
    for _name, _model, thinking, alternatives in candidates:
        assert isinstance(thinking, bool) and alternatives
        assert all(all(isinstance(a, str) for a in extra) for extra in alternatives)
    by_name = {c[0]: c for c in candidates}
    # R1: the registered format re-run drops the reasoning parser and keeps the replies in the server log
    assert by_name["r1-llama-8b-raw"][3] == [["--enable-log-requests", "--enable-log-outputs"]]
    # Olmo: the parser made for it first, then none; GLM and the 14B model: no extra argument
    assert by_name["olmo3-7b-think-r2"][3][0][:2] == ["--reasoning-parser", "olmo3"]
    assert by_name["olmo3-7b-think-r2"][3][1] == by_name["r1-llama-8b-raw"][3][0]
    assert by_name["glm4-9b"][3] == [[]] and by_name["qwen3-14b-awq"][3] == [[]]
    assert by_name["glm4-9b"][2] is False and by_name["qwen3-14b-awq"][2] is True


def test_every_command_the_notebook_builds_is_accepted_by_the_command_line() -> None:
    recorded: list[list[str]] = []
    names = _namespace(recorded)
    _definitions(names)
    for name, model, thinking, extra in names["CANDIDATES"]:
        store = f"/kaggle/working/trial-{name}.sqlite"
        names["serve"](
            model,
            thinking,
            store,
            f"/kaggle/working/vllm-{name}.log",
            extra_args=extra,
            timeout=720,
        )
        names["collect"]("trial", model, thinking, store, 40, 36, seed=names["TRIAL_SEED"])
    chosen = ("ibm-granite/granite-3.3-8b-instruct", False, ["--reasoning-parser", "deepseek_r1"])
    names["serve"](*chosen[:2], names["STORE"], "/kaggle/working/vllm.log", "", chosen[2])
    names["collect"](
        "main", chosen[0], True, names["STORE"], 400, 32, 40, ["library_fines", "lab_protocol"]
    )

    parser = _parser()
    parsed = [parser.parse_args(command[1:]) for command in recorded]
    served = [a for a in parsed if a.command == "serve"]
    ran = [a for a in parsed if a.command == "run"]
    assert len(served) == 4 and len(ran) == 4
    # the reasoning parser reaches vLLM as two separate words, and only where the setting asks for it
    assert [a.vllm_arg for a in served] == [
        None,
        ["--reasoning-parser", "deepseek_r1"],
        ["--reasoning-parser", "deepseek_r1"],
        ["--reasoning-parser", "deepseek_r1"],
    ]
    assert all(a.timeout == 720 for a in served[:3]) and served[3].timeout == 1800
    assert [a.preset for a in ran] == ["trial", "trial", "trial", "main"]
    assert [a.seed for a in ran] == [names["TRIAL_SEED"]] * 3 + [names["SEED"]]
    assert [a.thinking for a in ran] == [False, True, True, True]
    assert ran[3].tasks == ["library_fines", "lab_protocol"] and ran[0].tasks is None


def _run_round_two(
    tmp_path: Path, refuse: str | None = None
) -> tuple[list[list[str]], dict[str, Any]]:
    """Round 2's run cell, with commands recorded instead of run and the waits removed."""
    recorded: list[list[str]] = []
    names = _namespace(recorded, ROUND_2, work=str(tmp_path), refuse=refuse)
    _definitions(names, ROUND_2)
    names["time"] = types.SimpleNamespace(time=time.time, sleep=lambda seconds: None)
    exec(compile(_source(5, ROUND_2), "run", "exec"), names)
    return recorded, names


def test_round_two_commands_are_accepted_and_each_setting_runs_the_trial(tmp_path: Path) -> None:
    recorded, names = _run_round_two(tmp_path)
    parser = _parser()
    parsed = [parser.parse_args(command[1:]) for command in recorded]
    served = [a for a in parsed if a.command == "serve"]
    ran = [a for a in parsed if a.command == "run"]
    compared = [a for a in parsed if a.command == "compare"]
    stopped = [a for a in parsed if a.command == "stop"]
    # each setting is started once (the first set of arguments works) and then run on the trial
    assert len(ran) == 4 and len(compared) == 4 and len(stopped) == 4
    assert [a.model for a in ran] == [c[1] for c in names["CANDIDATES"]]
    assert [a.preset for a in ran] == ["trial"] * 4
    assert [a.seed for a in ran] == [names["TRIAL_SEED"]] * 4
    assert [a.thinking for a in ran] == [False, True, True, True]
    assert all(a.tasks is None for a in ran)  # all 12 tasks
    # the thinking settings go through the helper's two attempts only when the first fails: here, one start each
    assert [a.vllm_arg for a in served if a.max_model_len == 16384] == [None]  # GLM: the default
    thinking_served = [a for a in served if a.max_model_len == 32768]
    assert len(thinking_served) == 3 and all(
        a.gpu_memory_utilization == 0.95 for a in thinking_served
    )
    assert [a.vllm_arg for a in thinking_served] == [
        ["--enable-log-requests", "--enable-log-outputs"],
        ["--reasoning-parser", "olmo3", "--enable-log-requests", "--enable-log-outputs"],
        None,
    ]
    # the table after each setting covers the stores run so far
    assert [len(a.store) for a in compared] == [1, 2, 3, 4]
    # the arguments each setting really started with are saved for the analysis script
    saved = {
        p.name: json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("serve-*.json")
    }
    assert sorted(saved) == [f"serve-{c[0]}.json" for c in sorted(names["CANDIDATES"])]
    assert saved["serve-olmo3-7b-think-r2.json"]["serve_args"][:2] == [
        "--reasoning-parser",
        "olmo3",
    ]


def test_round_two_tries_olmo_without_its_parser_when_vllm_refuses_it(tmp_path: Path) -> None:
    recorded, _names = _run_round_two(tmp_path, refuse="--vllm-arg=olmo3")
    parser = _parser()
    olmo_serves = [
        parser.parse_args(command[1:])
        for command in recorded
        if "serve" in command and "allenai/Olmo-3-7B-Think" in command
    ]
    # the helper tries 0.95 and then 0.90 with the parser, then the second set of arguments starts
    assert [a.gpu_memory_utilization for a in olmo_serves] == [0.95, 0.90, 0.95]
    assert [a.vllm_arg is not None and "olmo3" in a.vllm_arg for a in olmo_serves] == [
        True,
        True,
        False,
    ]
    assert len({a.log for a in olmo_serves[:2]}) == 1 and olmo_serves[2].log != olmo_serves[0].log
    saved = json.loads((tmp_path / "serve-olmo3-7b-think-r2.json").read_text(encoding="utf-8"))
    assert saved["serve_args"] == ["--enable-log-requests", "--enable-log-outputs"]
    # the other settings are not lost
    assert (
        sum(1 for a in map(parser.parse_args, [c[1:] for c in recorded]) if a.command == "run") == 4
    )


def test_round_two_skips_a_setting_that_never_starts_and_runs_the_others(tmp_path: Path) -> None:
    recorded, _names = _run_round_two(tmp_path, refuse="zai-org/GLM-4-9B-0414")
    parser = _parser()
    ran = [a for a in (parser.parse_args(c[1:]) for c in recorded) if a.command == "run"]
    assert [a.model for a in ran] == [
        "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",
        "allenai/Olmo-3-7B-Think",
        "Qwen/Qwen3-14B-AWQ",
    ]
    assert not (tmp_path / "serve-glm4-9b.json").exists()
    assert (tmp_path / "serve-qwen3-14b-awq.json").exists()


def test_the_collection_will_not_start_without_a_chosen_model() -> None:
    names = _namespace([])
    names["PRESET"] = "main"
    with pytest.raises(AssertionError, match="Set MODEL"):
        exec(compile(_source(4), "server", "exec"), names)


@pytest.mark.parametrize("target", [ROUND_1, ROUND_2])
def test_the_last_cell_stops_the_server_and_prints_nothing_about_sealed_data(target: Path) -> None:
    """ADR 0030 section 6: no status or gate on the collection store before the single analysis."""
    for preset, expected in (("trial", ["ls"]), ("main", ["stop", "ls"])):
        recorded: list[list[str]] = []
        names = _namespace(recorded, target)
        _definitions(names, target)
        names["time"] = types.SimpleNamespace(time=time.time, sleep=lambda seconds: None)
        names["PRESET"] = preset
        exec(compile(_source(6, target), "finish", "exec"), names)
        assert [command[1] if command[0] != "ls" else "ls" for command in recorded] == expected
        assert not any(word in " ".join(c) for c in recorded for word in ("status", "gate"))
