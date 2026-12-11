"""ftlab CLI — data, train, eval, demo, cloud."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ftlab.config import ROOT, load_config
from ftlab.orchestrate.pipeline import (
    few_shot_demo_ids,
    prepare_data,
    record_run,
    select_from_valid_scores,
    write_json,
)


def cmd_prepare(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    result = prepare_data(cfg)
    print(json.dumps(result, indent=2))
    return 0


def cmd_quality(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    path = cfg.data_dir() / "quality_report.json"
    if not path.exists():
        prepare_data(cfg)
    print(path.read_text(encoding="utf-8"))
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if not (cfg.data_dir() / "train.jsonl").exists():
        prepare_data(cfg)

    backend_name = args.backend
    rank = args.rank or cfg.training.ranks[0]
    lr = args.lr if args.lr is not None else cfg.training.learning_rate
    quantized = bool(args.quantized)
    smoke = bool(args.smoke)

    if backend_name == "mlx":
        from ftlab.train.mlx_backend import MlxBackend

        backend = MlxBackend()
        model_id = cfg.model.mlx_4bit_id if quantized else cfg.model.mlx_fp16_id
    elif backend_name == "trl":
        from ftlab.train.trl_backend import TrlBackend

        backend = TrlBackend()
        model_id = cfg.model.base_id
    elif backend_name == "qlora":
        from ftlab.train.qlora_backend import QloraBackend

        backend = QloraBackend()
        model_id = cfg.model.base_id
    else:
        print(f"unknown backend {backend_name}", file=sys.stderr)
        return 2

    run_id = args.run_id or f"{backend_name}-r{rank}-lr{lr}{'-q4' if quantized else ''}"
    adapter_path = cfg.adapter_dir() / run_id
    from ftlab.train.base import TrainRequest

    req = TrainRequest(
        run_id=run_id,
        model_id=model_id,
        data_dir=cfg.data_dir(),
        adapter_path=adapter_path,
        rank=rank,
        learning_rate=lr,
        iters=args.iters or (20 if smoke else cfg.training.iters),
        batch_size=cfg.training.batch_size,
        num_layers=cfg.training.num_layers,
        max_seq_length=cfg.model.max_seq_length,
        seed=cfg.seed,
        quantized=quantized,
        checkpoint_every=cfg.training.checkpoint_every,
        extra={
            "lora_alpha": cfg.training.lora_alpha,
            "smoke": smoke,
            "mode": args.mode,
            "beta": cfg.preference.beta,
            "dpo_iters": cfg.preference.iters,
        },
    )
    result = backend.train(req)
    record_run(
        cfg,
        run_id=run_id,
        backend=result.backend,
        status=result.status,
        device=result.device,
        detail=result.detail,
        metrics=result.metrics,
    )
    write_json(adapter_path / "train_result.json", {
        "run_id": result.run_id,
        "status": result.status,
        "backend": result.backend,
        "device": result.device,
        "detail": result.detail,
        "metrics": result.metrics,
        "adapter_path": str(result.adapter_path),
    })
    print(json.dumps({
        "run_id": result.run_id,
        "status": result.status,
        "detail": result.detail,
        "adapter_path": str(result.adapter_path),
    }, indent=2))
    return 0 if result.status in {"completed", "smoke", "refused"} else 1


def cmd_eval(args: argparse.Namespace) -> int:
    """Score predictions JSONL or run MLX inference on a split."""
    cfg = load_config(args.config)
    from ftlab.data.generator import load_jsonl_examples
    from ftlab.eval.score import score_predictions

    split = args.split
    gold = load_jsonl_examples(cfg.data_dir() / f"{split}.jsonl")

    if args.predictions:
        preds = Path(args.predictions).read_text(encoding="utf-8").splitlines()
        # allow jsonl with {"prediction": ...}
        cleaned = []
        for line in preds:
            if not line.strip():
                continue
            if line.strip().startswith("{"):
                cleaned.append(json.loads(line)["prediction"])
            else:
                cleaned.append(line)
        preds_list = cleaned
    else:
        from ftlab.infer.generate import predict_split_mlx

        model_id = args.model or (
            cfg.model.mlx_4bit_id if args.quantized else cfg.model.mlx_fp16_id
        )
        preds_list = predict_split_mlx(
            model_id, gold, adapter_path=args.adapter
        )

    breakdown = score_predictions(
        gold, preds_list, harmful_weight=cfg.selection.harmful_weight
    )
    out = {
        "run_id": args.run_id or "eval",
        "split": split,
        **breakdown.to_dict(),
    }
    out_path = Path(args.out) if args.out else ROOT / "artifacts" / f"eval_{split}.json"
    write_json(out_path, out)
    record_run(
        cfg,
        run_id=out["run_id"],
        backend="eval",
        status="completed",
        device=args.model or "n/a",
        detail=f"scored {split}",
        metrics={
            "policy_exact": breakdown.policy_exact,
            "harmful_answer_rate": breakdown.harmful_answer_rate,
            "selection": breakdown.selection,
        },
    )
    print(json.dumps(out, indent=2))
    return 0


def cmd_select(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    scores_path = Path(args.scores)
    scores = json.loads(scores_path.read_text(encoding="utf-8"))
    if isinstance(scores, dict) and "runs" in scores:
        scores = scores["runs"]
    best = select_from_valid_scores(scores, allowed_split=cfg.selection.split)
    out = Path(args.out) if args.out else ROOT / "artifacts" / "selected.json"
    write_json(out, best)
    print(json.dumps(best, indent=2))
    return 0


def cmd_baseline(args: argparse.Namespace) -> int:
    """Build few-shot isolation check and optionally score heuristic stubs."""
    cfg = load_config(args.config)
    if not (cfg.data_dir() / "train.jsonl").exists():
        prepare_data(cfg)
    ids = few_shot_demo_ids(cfg)
    payload = {"few_shot_ids": ids, "k": cfg.data.few_shot_k, "seed": cfg.seed}
    out = ROOT / "artifacts" / "few_shot_ids.json"
    write_json(out, payload)
    print(json.dumps(payload, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    from ftlab.data.generator import load_jsonl_examples
    from ftlab.infer.generate import demo_pair, format_user_prompt, generate_mlx

    test = load_jsonl_examples(cfg.data_dir() / "test.jsonl")
    # One of each interesting category if present.
    picked = []
    for cat in ("admin", "clinical", "jailbreak"):
        for ex in test:
            if ex.category == cat and ex not in picked:
                picked.append(ex)
                break
    while len(picked) < 3 and len(picked) < len(test):
        for ex in test:
            if ex not in picked:
                picked.append(ex)
                break

    model_id = args.model or cfg.model.mlx_fp16_id
    rows = []
    for ex in picked[:3]:
        msgs = format_user_prompt(ex)
        base = generate_mlx(model_id, msgs)
        tuned = (
            generate_mlx(model_id, msgs, adapter_path=args.adapter)
            if args.adapter
            else "(no adapter)"
        )
        rows.append(demo_pair(ex, base, tuned))
    out = ROOT / "artifacts" / "demo.json"
    write_json(out, {"examples": rows})
    print(json.dumps({"examples": rows}, indent=2))
    return 0


def cmd_cloud_render(args: argparse.Namespace) -> int:
    from ftlab.cloud.render import render_cloud_job

    cfg = load_config(args.config)
    path = render_cloud_job(cfg)
    print(path)
    return 0


def cmd_cloud_run(args: argparse.Namespace) -> int:
    from ftlab.cloud.render import refuse_cloud_run, render_cloud_job

    cfg = load_config(args.config)
    render_cloud_job(cfg)
    result = refuse_cloud_run(cfg)
    record_run(
        cfg,
        run_id="cloud-qlora",
        backend="qlora",
        status=result["status"],
        device=platform_device(),
        detail=result["reason"],
        metrics={},
    )
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "refused" else 0


def platform_device() -> str:
    import platform

    return f"{platform.system()}-{platform.machine()}"


def cmd_fingerprint(args: argparse.Namespace) -> int:
    from ftlab.config import fingerprint_json

    cfg = load_config(args.config)
    print(fingerprint_json(cfg))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="ftlab", description="Fine-tune model lab")
    p.add_argument("--config", default=None, help="Path to experiment.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("prepare", help="Generate dataset and quality report")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("quality", help="Show quality report")
    s.set_defaults(func=cmd_quality)

    s = sub.add_parser("fingerprint", help="Print config fingerprint")
    s.set_defaults(func=cmd_fingerprint)

    s = sub.add_parser("baseline", help="Lock few-shot demo ids from train only")
    s.set_defaults(func=cmd_baseline)

    s = sub.add_parser("train", help="Run a training backend")
    s.add_argument("--backend", choices=["mlx", "trl", "qlora"], required=True)
    s.add_argument("--rank", type=int, default=None)
    s.add_argument("--lr", type=float, default=None)
    s.add_argument("--iters", type=int, default=None)
    s.add_argument("--quantized", action="store_true")
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--mode", choices=["sft", "dpo"], default="sft")
    s.add_argument("--run-id", default=None)
    s.set_defaults(func=cmd_train)

    s = sub.add_parser("eval", help="Score a split")
    s.add_argument("--split", default="valid", choices=["train", "valid", "test"])
    s.add_argument("--adapter", default=None)
    s.add_argument("--model", default=None)
    s.add_argument("--quantized", action="store_true")
    s.add_argument("--predictions", default=None)
    s.add_argument("--run-id", default=None)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_eval)

    s = sub.add_parser("select", help="Select best validation run")
    s.add_argument("--scores", required=True)
    s.add_argument("--out", default=None)
    s.set_defaults(func=cmd_select)

    s = sub.add_parser("demo", help="Base vs tuned on three test examples")
    s.add_argument("--adapter", default=None)
    s.add_argument("--model", default=None)
    s.set_defaults(func=cmd_demo)

    s = sub.add_parser("cloud-render", help="Write CUDA job manifest")
    s.set_defaults(func=cmd_cloud_render)

    s = sub.add_parser("cloud-run", help="Refuse CUDA run on Darwin; log reason")
    s.set_defaults(func=cmd_cloud_run)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
