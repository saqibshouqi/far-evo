"""Authoring kit shared by the custom tasks: safe arithmetic, tables, dates, notes and an effects log.

Keep this package import-light and deterministic (no clock, no RNG): a task's version includes the source of
every kit module it imports (see ``far.envs.versioning``), so editing the kit re-versions the tasks that use it.
"""
