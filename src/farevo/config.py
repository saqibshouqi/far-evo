"""What to collect, with which model, and the fingerprint that pins what the stored data means.

The settings split in two. ``ActorSettings`` and the seed change what a record *means*, so they are part of the
fingerprint and one store can never mix them. ``Plan`` only says how *much* to collect, so a store filled with the
pilot plan can be topped up with the main plan later.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

from far.agent.parser import PARSER_VERSION
from far.agent.prompts import PROMPT_VERSION
from far.domain.enums import FaultCode
from far.envs.registry import TaskRegistry
from far.envs.tasks import CORE_TASK_MODULES
from far.faults.sites import ALL_CODES
from far.version import compute_tree_hash
from pydantic import BaseModel, ConfigDict, Field, model_validator

ENGINE_VERSION = 2
"""Bump whenever a change alters what stored data means: fault injection, memory refresh, the state key, run rules.

2: a reply cut off mid-reasoning counts as no answer, instead of being parsed and remembered."""

DEFAULT_SEED = (
    4_000_037  # disjoint from study 1's calibration (1_000_003) and baseline (2_000_033) seeds
)


def canonical_json(value: Any) -> str:
    """One stable JSON text for a JSON-safe value: sorted keys, no spaces."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: Any) -> str:
    """SHA-256 of the canonical JSON of ``value``."""
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes, read in blocks (a store can be hundreds of megabytes)."""
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def derive_seed(*parts: object) -> int:
    """A 31-bit sampling seed that depends only on ``parts``, so a re-run job samples the same way."""
    raw = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(raw[:4], "big") >> 1


@lru_cache(maxsize=1)
def core_registry() -> TaskRegistry:
    """The 12 core tasks of study 1."""
    return TaskRegistry(CORE_TASK_MODULES)


@lru_cache(maxsize=1)
def far_tree_hash() -> str:
    return compute_tree_hash()


@lru_cache(maxsize=1)
def farevo_source_hash() -> str:
    """SHA-256 (16 hex) of this package's source, recorded per session for provenance."""
    root = Path(__file__).resolve().parent
    hasher = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        hasher.update(path.relative_to(root).as_posix().encode())
        hasher.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return hasher.hexdigest()[:16]


class ActorSettings(BaseModel):
    """The agent's model and sampling settings (study 1's: temperature 0.3, JSON mode, 3 parse failures).

    With thinking on, the command line turns JSON mode off (the reply starts with reasoning, not with JSON), and
    uses the model's recommended temperature 0.6 and more room to write."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    temperature: float = Field(0.3, ge=0.0, le=2.0)
    max_tokens: int = Field(1024, ge=16)
    json_mode: bool = True
    thinking: bool = False  # Qwen3 thinking mode (study 1's actor: off)
    parse_failure_limit: int = Field(3, ge=1)

    @property
    def digest(self) -> str:
        return digest(self.model_dump(mode="json"))


class Plan(BaseModel):
    """How much to collect. Safe to raise between sessions: planning is idempotent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tasks: tuple[str, ...] = Field(min_length=1)
    clean_reps: int = Field(ge=1)
    codes: tuple[FaultCode, ...] = ALL_CODES
    sites_per_code: int = Field(1, ge=0)
    replicates_clean: int = Field(3, ge=1)  # resume samples at boundaries before the mistake
    replicates_after: int = Field(2, ge=1)  # after the mistake, and on natural failures
    refresh: bool = True  # also resume with the memory refreshed from read-only tools
    max_planted_failures: int = Field(13, ge=0)  # per task: failed fault runs that get resumes
    # A task whose restarts cost far more than the others' can have a lower cap of its own.
    max_planted_failures_by_task: dict[str, Annotated[int, Field(ge=0)]] = Field(
        default_factory=dict
    )
    max_natural_failures: int = Field(2, ge=0)  # per task: failed clean runs that get resumes

    @model_validator(mode="after")
    def _tasks_exist(self) -> Plan:
        named = set(self.tasks) | set(self.max_planted_failures_by_task)
        unknown = sorted(named - set(core_registry().ids))
        if unknown:
            msg = f"unknown core tasks: {unknown}; known: {core_registry().ids}"
            raise ValueError(msg)
        return self

    def planted_cap(self, task_id: str) -> int:
        """How many failed fault runs of this task get restarts."""
        return self.max_planted_failures_by_task.get(task_id, self.max_planted_failures)


def _core_ids() -> tuple[str, ...]:
    return tuple(core_registry().ids)


def presets() -> Mapping[str, Plan]:
    """The model trial, and the three campaign sizes of the proposal's call budget."""
    return {
        "trial": Plan(  # which model setting can do the tasks? clean runs only, nothing follows from them
            tasks=_core_ids(),
            clean_reps=3,
            sites_per_code=0,
            refresh=False,
            max_planted_failures=0,
            max_natural_failures=0,
        ),
        "smoke": Plan(  # does every part work on this machine? natural failures count, so restarts always run
            tasks=("library_fines", "order_fulfilment", "incident_response"),
            clean_reps=1,
            replicates_clean=2,
            replicates_after=2,
            max_planted_failures=1,
            max_natural_failures=1,
        ),
        "pilot": Plan(  # the model gate: enough restarts to see whether repeats agree; main tops them up
            tasks=_core_ids(),
            clean_reps=5,
            replicates_clean=2,
            refresh=False,
            max_planted_failures=1,
            max_natural_failures=0,
        ),
        "main": Plan(  # restarts for up to 22 planted (meeting_scheduler: 6) and 2 natural failures per task
            tasks=_core_ids(),
            clean_reps=40,
            replicates_clean=2,  # two repeats first, for more failures; raising it later tops them up
            # 13 until 19 Dec 2026. Three tasks never pass a clean run, so only nine can supply planted failures,
            # and nine times 13 is short of the proposal's 150. 22 is 15 percent of 150, the largest share one task
            # should hold. The plan is not in the fingerprint, so a stored campaign takes the higher cap as it is.
            max_planted_failures=22,
            # From 20 Dec 2026. meeting_scheduler's failures loop to the step limit, so its restarts cost about
            # 1.4 million tokens a failure against 0.4 for the others, a third of sessions 4 and 5. It keeps the six
            # it had then. Raising this later queues the restarts it skipped (planning is retroactive).
            max_planted_failures_by_task={"meeting_scheduler": 6},
            max_natural_failures=2,
        ),
    }


class CampaignConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    actor: ActorSettings
    plan: Plan
    seed: int = DEFAULT_SEED

    def fingerprint(self) -> dict[str, Any]:
        """Everything that changes what a stored record means."""
        return {
            "engine_version": ENGINE_VERSION,
            "far_tree_hash": far_tree_hash(),
            "prompt_version": PROMPT_VERSION,
            "parser_version": PARSER_VERSION,
            "task_versions": core_registry().versions,
            "actor": self.actor.model_dump(mode="json"),
            "seed": self.seed,
        }
