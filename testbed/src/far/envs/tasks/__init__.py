"""Task modules. To add a task: create a module under ``smoke/`` or ``core/`` exposing ``TASK`` and list it below.

There is no magic scanning. Then run ``uv run poe test`` (the parametrised contract suites validate it) and
``uv run poe tasks:lock`` (records the task's version in ``docs/reference/task-versions.lock.json``).
"""

from __future__ import annotations

from types import ModuleType

from far.envs.tasks.core import (
    bug_triage,
    data_cleanup,
    expense_report,
    grade_book,
    incident_response,
    inventory_reorder,
    lab_protocol,
    library_fines,
    meeting_scheduler,
    order_fulfilment,
    research_digest,
    travel_booking,
)
from far.envs.tasks.smoke import calc_chain, inventory_update, todo_subgoals

SMOKE_TASK_MODULES: tuple[ModuleType, ...] = (calc_chain, inventory_update, todo_subgoals)
CORE_TASK_MODULES: tuple[ModuleType, ...] = (
    library_fines,
    expense_report,
    grade_book,
    meeting_scheduler,
    travel_booking,
    order_fulfilment,
    bug_triage,
    data_cleanup,
    inventory_reorder,
    incident_response,
    lab_protocol,
    research_digest,
)

ALL_TASK_MODULES: tuple[ModuleType, ...] = (*SMOKE_TASK_MODULES, *CORE_TASK_MODULES)
