"""FAR-Evo data engine (module M1 of the FAR-Evo proposal).

Runs the study-1 tasks with a local open model, plants faults, resumes failed runs and stores every outcome, so that
later modules (checks, risk model, simulator, genetic search) can score policies without new model calls.

Study-1 code (the ``far`` package) is imported unchanged; nothing here writes to it.
"""

__version__ = "0.1.0"
