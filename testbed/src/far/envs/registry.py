"""Task registry: explicit task modules (plus manifest-defined episodes), versioned by dependency-aware hashes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from types import ModuleType
from typing import TYPE_CHECKING

from far.domain.enums import EnvKind, Suite
from far.domain.task import TaskDoc
from far.envs.base import TaskEnvironment, TaskSpec
from far.envs.versioning import module_version
from far.envs.world import DictWorldEnv, plan_subgoal_steps

if TYPE_CHECKING:
    from far.envs.alfworld.client import AlfWorldClient

EnvFactory = Callable[[TaskSpec], TaskEnvironment]


def _dict_world(spec: TaskSpec) -> TaskEnvironment:
    return DictWorldEnv(spec)


@dataclass(frozen=True)
class RegisteredTask:
    """A task spec, its version and how to build its environment (dict world unless a factory says otherwise)."""

    spec: TaskSpec
    version: str
    env_factory: EnvFactory = _dict_world

    @cached_property
    def doc(self) -> TaskDoc:
        steps = plan_subgoal_steps(self.spec) if self.spec.env_kind is EnvKind.DICT_WORLD else {}
        return self.spec.to_doc(self.version, subgoal_steps=steps)

    def new_env(self) -> TaskEnvironment:
        return self.env_factory(self.spec)


class TaskRegistry:
    def __init__(
        self, modules: Iterable[ModuleType], *, extra: Iterable[RegisteredTask] = ()
    ) -> None:
        self._tasks: dict[str, RegisteredTask] = {}
        for module in modules:
            spec: TaskSpec = module.TASK
            self._add(RegisteredTask(spec=spec, version=module_version(module)))
        for task in extra:
            self._add(task)

    def _add(self, task: RegisteredTask) -> None:
        if task.spec.id in self._tasks:
            msg = f"duplicate task id {task.spec.id!r}"
            raise ValueError(msg)
        self._tasks[task.spec.id] = task

    @classmethod
    def default(cls, *, alfworld_client: AlfWorldClient | None = None) -> TaskRegistry:
        """Smoke + core modules, plus the committed ALFWorld slice (listed even without Docker).

        Without ``alfworld_client`` the ALFWorld tasks are catalogued but cannot build an environment.
        """
        # Local imports avoid import cycles (the ALFWorld modules import this one).
        from far.envs.alfworld.manifest import read_manifest  # noqa: PLC0415
        from far.envs.alfworld.specs import registered_tasks  # noqa: PLC0415
        from far.envs.tasks import ALL_TASK_MODULES  # noqa: PLC0415

        manifest = read_manifest()
        extra = registered_tasks(manifest, alfworld_client) if manifest else []
        return cls(ALL_TASK_MODULES, extra=extra)

    def get(self, task_id: str) -> RegisteredTask:
        try:
            return self._tasks[task_id]
        except KeyError:
            msg = f"unknown task {task_id!r}"
            raise KeyError(msg) from None

    def __contains__(self, task_id: object) -> bool:
        return task_id in self._tasks

    def all(self) -> Sequence[RegisteredTask]:
        return list(self._tasks.values())

    def by_suite(self, *suites: Suite) -> list[RegisteredTask]:
        return [t for t in self._tasks.values() if t.spec.suite in suites]

    def runnable(self, kinds: Iterable[EnvKind]) -> list[RegisteredTask]:
        """Tasks whose environment kind is in ``kinds`` (availability of a kind is a service concern)."""
        wanted = set(kinds)
        return [t for t in self._tasks.values() if t.spec.env_kind in wanted]

    @property
    def ids(self) -> list[str]:
        return list(self._tasks)

    @property
    def versions(self) -> dict[str, str]:
        return {t.spec.id: t.version for t in self._tasks.values()}
