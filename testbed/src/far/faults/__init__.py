"""Fault planning: where each fault can be planted in a clean run, what it changes, and which forks to run.

The planner reads only stored data (a clean run's steps and the task's tools). Nothing in this package calls a model.
"""
