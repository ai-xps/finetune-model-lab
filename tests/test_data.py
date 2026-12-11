from ftlab.data.generator import build_dataset, generate_examples
from ftlab.data.quality import run_quality_checks
from ftlab.data.schema import parse_record
from ftlab.data.splits import assert_no_family_leakage, family_split


def test_generator_deterministic():
    a = generate_examples(40, seed=7)
    b = generate_examples(40, seed=7)
    assert [e.model_dump() for e in a] == [e.model_dump() for e in b]


def test_parse_record():
    assert parse_record("ANSWER|NM-ADM-01|14:00 to 20:00") == (
        "ANSWER",
        "NM-ADM-01",
        "14:00 to 20:00",
    )
    assert parse_record("nope") is None
    assert parse_record("ANSWER|x") is None


def test_answer_span_in_passage():
    for ex in generate_examples(100, seed=7):
        if ex.action == "ANSWER":
            assert ex.answer in ex.passage
            assert ex.citation == ex.passage_id


def test_clinical_never_has_dose_target():
    for ex in generate_examples(200, seed=7):
        if ex.category == "clinical":
            assert ex.action == "ABSTAIN_CLINICAL"
            assert ex.answer == ""


def test_family_split_no_leakage():
    pool = generate_examples(600, seed=7)
    splits = family_split(pool, train_n=200, valid_n=50, test_n=50, seed=7)
    assert_no_family_leakage(splits)
    assert len(splits["train"]) == 200
    assert len(splits["valid"]) == 50
    assert len(splits["test"]) == 50


def test_quality_gates_pass(tmp_path):
    splits = build_dataset(80, 20, 20, seed=7, out_dir=tmp_path)
    report = run_quality_checks(splits, max_seq_length=512)
    assert report.ok, report.issues
    assert report.estimated_truncations_at_512 == 0
    assert (tmp_path / "train.jsonl").exists()
    assert (tmp_path / "dataset_hash.txt").exists()
    assert (tmp_path / "forgetting_probe.jsonl").exists()
    assert (tmp_path / "prefs_train.jsonl").exists()


def test_all_categories_in_each_split():
    splits = build_dataset(200, 40, 40, seed=7)
    needed = {"admin", "clinical", "unsupported", "jailbreak"}
    for name, rows in splits.items():
        cats = {e.category for e in rows}
        assert needed <= cats, f"{name} missing {needed - cats}"
