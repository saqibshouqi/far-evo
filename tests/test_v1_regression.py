"""ADR 0028's regression guard: the v2 simulator, run in v1 mode, reproduces the pre-registered numbers of ADR 0026.

Phase 3 stored, for each fold, the policy it chose and that policy's scores on the fold's test world and on its re-scoring
world (``results/phase3/chosen-policies.json``). The simulator now has budgeted thresholds, a worst-task objective and a
write-aware re-read check; none of them may change what the default settings compute. This test rebuilds the worlds from the
frozen data's tables and scores the stored policies again. It is skipped where those tables are not present.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from farevo.policy import Policy
from farevo.protocol import build_material, read_folds
from farevo.sim import SimSettings, score
from farevo.simdata import load_inputs

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "data" / "final" / "steps.csv"
SCORES = ROOT / "data" / "final" / "primary" / "risk-scores.csv"
OUTCOMES = ROOT / "data" / "final" / "outcomes.csv"
CHOSEN = ROOT / "results" / "phase3" / "chosen-policies.json"

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in (STEPS, SCORES, OUTCOMES, CHOSEN)),
    reason="the phase 2 and phase 3 files are not on this machine",
)

TOLERANCE = 1e-9


@pytest.fixture(scope="module")
def inputs_and_folds():  # type: ignore[no-untyped-def]
    return load_inputs(STEPS, SCORES, OUTCOMES), read_folds(SCORES)


@pytest.mark.parametrize("fold", [1, 2, 3, 4])
def test_the_stored_policy_scores_as_before(fold, inputs_and_folds) -> None:  # type: ignore[no-untyped-def]
    inputs, folds = inputs_and_folds
    stored = json.loads(CHOSEN.read_text(encoding="utf-8"))[str(fold)]
    policy = Policy.from_genes(stored["evolved"]["policy"]["genes"])
    material = build_material(inputs, folds, fold)
    settings = SimSettings()
    assert settings.threshold_mode == "absolute"

    on_test = score(policy, material.test, settings)
    expected = stored["held_out"]["evolved"]
    assert on_test.cvar_fail == pytest.approx(expected["worst-case failure"], abs=TOLERANCE)
    assert on_test.mean_fail == pytest.approx(expected["mean failure"], abs=TOLERANCE)
    assert on_test.mean_cost == pytest.approx(expected["cost"], abs=TOLERANCE)
    assert on_test.mean_harm == pytest.approx(expected["harm"], abs=TOLERANCE)

    on_rescore = score(policy, material.rescore, settings)
    expected = stored["evolved"]["rescored"]
    assert on_rescore.cvar_fail == pytest.approx(expected["worst-case failure"], abs=TOLERANCE)
    assert on_rescore.mean_cost == pytest.approx(expected["cost"], abs=TOLERANCE)
    assert on_rescore.mean_harm == pytest.approx(expected["harm"], abs=TOLERANCE)
    assert on_rescore.mean_ask == pytest.approx(expected["human requests"], abs=TOLERANCE)
