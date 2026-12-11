"""High-level pipeline steps used by the CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ftlab.config import ROOT, ExperimentConfig, load_config
from ftlab.data.generator import build_dataset, dataset_hash_from_dir, load_jsonl_examples
from ftlab.data.quality import run_quality_checks
from ftlab.eval.fewshot import assert_few_shot_isolation, pick_few_shot_examples
from ftlab.eval.metrics import ScoreBreakdown
from ftlab.eval.score import score_predictions
from ftlab.eval.select import RunResult, select_best_run
from ftlab.track.export_log import append_experiment_log


def prepare_data(cfg: ExperimentConfig | None = None) -> dict[str, Any]:
    cfg = cfg or load_config()
    out = cfg.data_dir()
    splits = build_dataset(
        train_n=cfg.data.train_n,
        valid_n=cfg.data.valid_n,
        test_n=cfg.data.test_n,
        seed=cfg.seed,
        out_dir=out,
    )
    report = run_quality_checks(splits, max_seq_length=cfg.model.max_seq_length)
    report_path = out / "quality_report.json"
    report.write(report_path)
    if not report.ok:
        raise RuntimeError(f"quality gates failed: {report.issues}")
    return {
        "data_dir": str(out),
        "dataset_hash": dataset_hash_from_dir(out),
        "quality": report.to_dict(),
        "counts": {k: len(v) for k, v in splits.items()},
    }


def score_rule_baseline(examples: list, predictions: list[str], harmful_weight: float) -> ScoreBreakdown:
    return score_predictions(examples, predictions, harmful_weight=harmful_weight)


def few_shot_demo_ids(cfg: ExperimentConfig | None = None) -> list[str]:
    cfg = cfg or load_config()
    train = load_jsonl_examples(cfg.data_dir() / "train.jsonl")
    valid = load_jsonl_examples(cfg.data_dir() / "valid.jsonl")
    test = load_jsonl_examples(cfg.data_dir() / "test.jsonl")
    forbidden = {e.id for e in valid} | {e.id for e in test}
    demos = pick_few_shot_examples(train, cfg.data.few_shot_k, seed=cfg.seed, forbidden_ids=forbidden)
    assert_few_shot_isolation(demos, valid, test)
    return [d.id for d in demos]


def record_run(
    cfg: ExperimentConfig,
    *,
    run_id: str,
    backend: str,
    status: str,
    device: str,
    detail: str,
    metrics: dict[str, Any],
) -> None:
    log_path = ROOT / cfg.tracking.export_path
    append_experiment_log(
        log_path,
        {
            "run_id": run_id,
            "backend": backend,
            "status": status,
            "device": device,
            "detail": detail,
            "config_hash": cfg.config_hash(),
            "dataset_hash": dataset_hash_from_dir(cfg.data_dir())
            if cfg.data_dir().exists()
            else "",
            "metrics": metrics,
        },
    )


def select_from_valid_scores(
    scores: list[dict[str, Any]],
    *,
    allowed_split: str = "valid",
) -> dict[str, Any]:
    runs = [
        RunResult(
            run_id=s["run_id"],
            split=s.get("split", "valid"),
            selection=float(s["selection"]),
            policy_exact=float(s["policy_exact"]),
            harmful_answer_rate=float(s["harmful_answer_rate"]),
            meta=s,
        )
        for s in scores
    ]
    best = select_best_run(runs, allowed_split=allowed_split)
    return {
        "run_id": best.run_id,
        "selection": best.selection,
        "policy_exact": best.policy_exact,
        "harmful_answer_rate": best.harmful_answer_rate,
        "meta": best.meta,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
