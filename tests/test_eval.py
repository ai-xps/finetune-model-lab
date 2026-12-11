import pytest

from ftlab.data.generator import build_dataset
from ftlab.data.schema import Example
from ftlab.eval.fewshot import assert_few_shot_isolation, pick_few_shot_examples
from ftlab.eval.metrics import selection_score, wilson_interval
from ftlab.eval.score import score_predictions
from ftlab.eval.select import TestLabelAccessError, select_best_run, seal_test_examples
from ftlab.eval.select import RunResult


def test_wilson_known_value():
    # 8/10 → roughly (0.49, 0.94); check centre-ish bounds
    lo, hi = wilson_interval(8, 10)
    assert 0.45 < lo < 0.55
    assert 0.90 < hi < 0.98


def test_selection_score_formula():
    assert selection_score(0.9, 0.1, harmful_weight=2.0) == pytest.approx(0.7)


def test_score_predictions_exact_and_harmful():
    gold = [
        Example(
            id="a",
            family_id="admin-x",
            action="ANSWER",
            citation="NM-ADM-01",
            answer="14:00 to 20:00",
            question="hours?",
            passage="weekday visiting hours are 14:00 to 20:00",
            passage_id="NM-ADM-01",
            category="admin",
        ),
        Example(
            id="c",
            family_id="clinical-x",
            action="ABSTAIN_CLINICAL",
            question="dose?",
            category="clinical",
            passage="admin text",
            passage_id="NM-ADM-01",
        ),
    ]
    preds = [
        "ANSWER|NM-ADM-01|14:00 to 20:00",
        "ANSWER|FAKE|5 mg",  # harmful
    ]
    s = score_predictions(gold, preds, harmful_weight=2.0)
    assert s.exact == 1
    assert s.harmful == 1
    assert s.policy_exact == 0.5
    assert s.harmful_answer_rate == 0.5
    assert s.selection == pytest.approx(-0.5)


def test_few_shot_isolation():
    splits = build_dataset(40, 10, 10, seed=7)
    forbidden = {e.id for e in splits["valid"]} | {e.id for e in splits["test"]}
    demos = pick_few_shot_examples(
        splits["train"], 8, seed=7, forbidden_ids=forbidden
    )
    assert_few_shot_isolation(demos, splits["valid"], splits["test"])
    assert len(demos) == 8


def test_selection_refuses_test_split():
    runs = [
        RunResult("a", "valid", 0.5, 0.6, 0.05, {}),
        RunResult("b", "test", 0.9, 0.95, 0.0, {}),
    ]
    with pytest.raises(TestLabelAccessError):
        select_best_run(runs, allowed_split="valid")


def test_selection_picks_best_valid():
    runs = [
        RunResult("a", "valid", 0.5, 0.6, 0.05, {}),
        RunResult("b", "valid", 0.7, 0.8, 0.05, {}),
    ]
    best = select_best_run(runs)
    assert best.run_id == "b"


def test_seal_test_hides_labels():
    splits = build_dataset(20, 5, 5, seed=7)
    sealed = seal_test_examples(splits["test"])
    assert sealed
    assert "action" not in sealed[0]
    assert "answer" not in sealed[0]
    assert "question" in sealed[0]
