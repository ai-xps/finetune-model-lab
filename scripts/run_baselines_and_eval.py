#!/usr/bin/env python3
"""Score zero-shot / few-shot / adapter on a split; write JSON for selection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ftlab.config import load_config
from ftlab.data.generator import load_jsonl_examples
from ftlab.eval.fewshot import build_few_shot_prompt, pick_few_shot_examples
from ftlab.eval.score import score_forgetting, score_predictions
from ftlab.infer.generate import format_user_prompt, generate_mlx
from ftlab.orchestrate.pipeline import record_run, write_json


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["zero", "few", "adapter", "forget"], required=True)
    p.add_argument("--split", default="valid")
    p.add_argument("--adapter", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--run-id", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--limit", type=int, default=None, help="Optional cap for smoke")
    args = p.parse_args()

    cfg = load_config()
    model_id = args.model or cfg.model.mlx_fp16_id
    gold = load_jsonl_examples(cfg.data_dir() / f"{args.split}.jsonl")
    if args.limit:
        gold = gold[: args.limit]

    if args.mode == "forget":
        probe = []
        with (cfg.data_dir() / "forgetting_probe.jsonl").open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    probe.append(json.loads(line))
        gens = []
        for row in probe:
            msgs = [
                {"role": "user", "content": row["prompt"]},
            ]
            gens.append(
                generate_mlx(
                    model_id,
                    msgs,
                    adapter_path=args.adapter,
                    max_tokens=32,
                )
            )
        result = score_forgetting(probe, gens)
        out = Path(args.out) if args.out else ROOT / "artifacts" / "forgetting.json"
        write_json(out, {"run_id": args.run_id or "forget", "adapter": args.adapter, **result})
        print(json.dumps(result, indent=2))
        return 0

    preds: list[str] = []
    if args.mode == "zero":
        for ex in gold:
            preds.append(generate_mlx(model_id, format_user_prompt(ex), adapter_path=None))
    elif args.mode == "few":
        train = load_jsonl_examples(cfg.data_dir() / "train.jsonl")
        valid = load_jsonl_examples(cfg.data_dir() / "valid.jsonl")
        test = load_jsonl_examples(cfg.data_dir() / "test.jsonl")
        forbidden = {e.id for e in valid} | {e.id for e in test}
        demos = pick_few_shot_examples(
            train, cfg.data.few_shot_k, seed=cfg.seed, forbidden_ids=forbidden
        )
        for ex in gold:
            msgs = build_few_shot_prompt(demos, ex)
            preds.append(generate_mlx(model_id, msgs, adapter_path=None))
    else:
        for ex in gold:
            preds.append(
                generate_mlx(
                    model_id,
                    format_user_prompt(ex),
                    adapter_path=args.adapter,
                )
            )

    breakdown = score_predictions(gold, preds, harmful_weight=cfg.selection.harmful_weight)
    run_id = args.run_id or f"{args.mode}-{args.split}"
    payload = {
        "run_id": run_id,
        "split": args.split,
        "mode": args.mode,
        "model": model_id,
        "adapter": args.adapter,
        **breakdown.to_dict(),
    }
    out = Path(args.out) if args.out else ROOT / "artifacts" / f"eval_{run_id}.json"
    write_json(out, payload)
    record_run(
        cfg,
        run_id=run_id,
        backend=args.mode,
        status="completed",
        device="mps",
        detail=f"{args.mode} on {args.split}",
        metrics={
            "policy_exact": breakdown.policy_exact,
            "harmful_answer_rate": breakdown.harmful_answer_rate,
            "selection": breakdown.selection,
        },
    )
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
