"""Validation-only model selection. Test labels are sealed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class SealedSplitAccessError(RuntimeError):
    """Raised if selection code is given test-split labels."""

    __test__ = False


# Back-compat alias (also hide from pytest collection when re-exported)
TestLabelAccessError = SealedSplitAccessError
TestLabelAccessError.__test__ = False  # type: ignore[attr-defined]


@dataclass
class RunResult:
    run_id: str
    split: str
    selection: float
    policy_exact: float
    harmful_answer_rate: float
    meta: dict[str, Any]


def select_best_run(runs: list[RunResult], *, allowed_split: str = "valid") -> RunResult:
    """Pick the run with highest selection score on the allowed split only."""
    if not runs:
        raise ValueError("no runs to select")
    for r in runs:
        if r.split != allowed_split:
            raise TestLabelAccessError(
                f"selection refused split={r.split!r}; only {allowed_split!r} allowed"
            )
    return max(runs, key=lambda r: (r.selection, r.policy_exact, -r.harmful_answer_rate))


def seal_test_examples(examples: list[Any]) -> list[dict[str, Any]]:
    """Return test rows without gold labels for inference-only consumers."""
    sealed = []
    for ex in examples:
        if hasattr(ex, "model_dump"):
            d = ex.model_dump()
        else:
            d = dict(ex)
        for key in ("action", "citation", "answer"):
            d.pop(key, None)
        sealed.append(d)
    return sealed
