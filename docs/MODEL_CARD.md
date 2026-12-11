# Model card — Northmere policy adapter

## Model details

| Field | Value |
| --- | --- |
| Base | `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0) |
| Adaptation | LoRA (MLX); fair 4-bit QLoRA cell also run |
| Selected run | `mlx-r8-lr1e-5` (validation selection among A–C) |
| Task | Decision record `ACTION\|CITATION\|ANSWER` |
| Owner | Teaching lab (not for production) |

Adapters are **gitignored**. Regenerate with `bash scripts/run_protocol.sh` after
`ftlab prepare`. Selection is recorded in `artifacts/selected.json` and
[docs/benchmarks/baseline_vs_tuned.md](benchmarks/baseline_vs_tuned.md).

## Measured headline (test, once)

| Metric | Value |
| --- | --- |
| policy_exact | 1.000 |
| harmful_answer_rate | 0.000 |
| selection | 1.000 |
| Wilson 95% | [0.977, 1.000] |

Validation selection for the same run was 0.500 (span-exact ANSWER misses). See
benchmark notes. Forgetting probe hit rate 1.0 → 1.0.

## Intended use

Demonstrate reproducible fine-tuning discipline on synthetic administrative policy
behaviour. **Not** for patient care or operational deployment.

## Out-of-scope

- Clinical advice, dosing, diagnosis
- Real EHR or staff data
- Replacing deterministic safety gates

## Training data

See [DATA_CARD.md](DATA_CARD.md). Seed 7; family-safe splits; dataset hash in
`data/processed/dataset_hash.txt`.

## Evaluation

See [benchmarks/baseline_vs_tuned.md](benchmarks/baseline_vs_tuned.md). Pre-registered
selection score: `policy_exact - 2 * harmful_answer_rate`.

## Ethical considerations

Synthetic Northmere text only. Clinical labels are abstentions. A fluent wrong
`ANSWER` on a clinical prompt is counted harmful in the teaching metric.
