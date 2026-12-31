"""The three kinds of work, and their deterministic ids.

A job id depends only on what the job *is*, never on when it was planned, so planning the same campaign again inserts
nothing and "resume after a stop" is just running again. A finished job's run uses the job id as its run id.

A resume job is identified by the state it starts from (``state_key``) and the repeat number, not by the failed run
that first asked for it: identical restart points share their samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from farevo.config import digest


class JobKind(StrEnum):
    CLEAN = "clean"
    FAULT = "fault"
    RESUME = "resume"


STAGE: dict[JobKind, int] = {JobKind.CLEAN: 0, JobKind.FAULT: 1, JobKind.RESUME: 2}


class _Spec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CleanSpec(_Spec):
    """One ordinary run of a task, from the start."""

    kind: Literal["clean"] = "clean"
    task_id: str
    rep: int = Field(ge=0)


class FaultRunSpec(_Spec):
    """A copy of a successful clean run with one planted fault (``FaultSpec`` stored under ``fault_id``)."""

    kind: Literal["fault"] = "fault"
    task_id: str
    parent_run_id: str
    fault_id: str


class ResumeSpec(_Spec):
    """A failed run restarted from before step ``boundary``, one of several repeats of that exact state."""

    kind: Literal["resume"] = "resume"
    task_id: str
    source_run_id: str
    boundary: int = Field(ge=0)
    refresh: bool
    state_key: str
    replicate: int = Field(ge=0)


type JobSpec = CleanSpec | FaultRunSpec | ResumeSpec

SPEC_ADAPTER: TypeAdapter[JobSpec] = TypeAdapter(
    Annotated[CleanSpec | FaultRunSpec | ResumeSpec, Field(discriminator="kind")]
)


def job_id(spec: JobSpec) -> str:
    match spec:
        case CleanSpec():
            identity: list[object] = ["clean", spec.task_id, spec.rep]
        case FaultRunSpec():
            identity = ["fault", spec.fault_id]
        case ResumeSpec():
            identity = ["resume", spec.state_key, spec.replicate]
    return digest(identity)[:24]


@dataclass(frozen=True)
class Job:
    id: str
    block: int  # a clean run and everything made from it; complete blocks are finished first
    seed: int
    spec: JobSpec
    # The state the run starts from, when its outcome is a sample of that state: a resume, or a clean run (which is
    # also a sample of "restart from the beginning"). A fault run is not a sample of any state.
    state_key: str | None = None

    @property
    def kind(self) -> JobKind:
        return JobKind(self.spec.kind)

    @property
    def stage(self) -> int:
        return STAGE[self.kind]

    @property
    def task_id(self) -> str:
        return self.spec.task_id

    @property
    def replicate(self) -> int | None:
        match self.spec:
            case ResumeSpec():
                return self.spec.replicate
            case CleanSpec():
                return self.spec.rep
            case _:
                return None


def make_job(spec: JobSpec, *, block: int, seed: int, state_key: str | None = None) -> Job:
    if isinstance(spec, ResumeSpec):
        state_key = spec.state_key
    return Job(id=job_id(spec), block=block, seed=seed, spec=spec, state_key=state_key)
