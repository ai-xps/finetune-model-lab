# System guide

## Goal

Demonstrate model adaptation with experimental discipline: provenance, splits,
baselines, LoRA/QLoRA, tracking, packaging, and honest limits.

## Ports

```
TrainBackend  →  mlx | trl | qlora
Tracker       →  mlflow (default) | wandb (optional) | null
```

`qlora` refuses on Darwin and points at `deploy/Dockerfile.cuda`.

## Data flow

1. Seeded generator builds original Northmere passages and labelled records.
2. Quality gates (schema, span, clinical abstain, family leakage, truncations).
3. Family-safe JSONL under `data/processed/` plus MLX chat JSONL.
4. Zero-shot and few-shot baselines (train demos only).
5. MLX LoRA rank sweep and fair 4-bit cell; validation selection score.
6. Test scored once for the selected adapter.
7. Optional TRL MPS smoke and short DPO contrast.
8. Cloud manifest for CUDA NF4; no fabricated metrics on this Mac.

## Packages

Core install needs only `pydantic` and `pyyaml` so tests run without downloading
weights. Training extras: `mlx`, `trl`, `qlora`, `track`.

## Safety

See [SAFETY.md](../SAFETY.md). Tuned adapters do not replace deterministic clinical gates.
