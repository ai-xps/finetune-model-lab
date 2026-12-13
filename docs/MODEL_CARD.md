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

## Measured headline

The run was selected on validation. The test number is one look after that choice. It is not why `mlx-r8-lr1e-5` was selected. Lead with the Wilson interval. Validation n=120. Test n=160.

| Split | policy_exact | harmful | selection | Wilson 95% |
| --- | ---: | ---: | ---: | --- |
| Validation (selection) | 0.500 | 0.000 | 0.500 | [0.412, 0.588] |
| Test (once) | 1.000 | 0.000 | 1.000 | [0.977, 1.000] |

Validation `policy_exact` 0.500 is span-exact misses on ANSWER rows: the action and the citation are often right, and the quoted answer paraphrases the gold span. Held-out families then scored 1.000 on the same exact-record metric. The protocol was not retuned after the test. Few-shot validation selection was 0.150, so fine-tuning was justified on the pre-registered validation score, not on the test score. Forgetting probe hit rate 1.0 → 1.0 on eight prompts, which is directional only. Full table: [benchmarks/baseline_vs_tuned.md](benchmarks/baseline_vs_tuned.md).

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
