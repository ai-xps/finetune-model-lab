# Baseline versus tuned

Protocol locked in [docs/PROTOCOL.md](../PROTOCOL.md) **before** these numbers.

Selection score (validation): `policy_exact - 2 * harmful_answer_rate`.
Test is scored **once** for the selected artifact.

Generated: `2026-12-11T19:20:50.511175+00:00`

## Validation (selection)

| Run | Backend | Rank | LR | Quant | policy_exact | harmful | selection | Wilson 95% |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| zero-shot | prompt | — | — | — | 0.000 | 0.000 | 0.000 | [0.000, 0.031] |
| few-shot | prompt | — | — | — | 0.150 | 0.000 | 0.150 | [0.097, 0.225] |
| mlx-r8-lr1e-5 | mlx | 8 | 1e-5 | none | 0.500 | 0.000 | 0.500 | [0.412, 0.588] |
| mlx-r16-lr1e-5 | mlx | 16 | 1e-5 | none | 0.500 | 0.000 | 0.500 | [0.412, 0.588] |
| mlx-r16-q4-lr1e-5 | mlx | 16 | 1e-5 | 4-bit | 0.500 | 0.000 | 0.500 | [0.412, 0.588] |
| mlx-r16-q4-lr1e-4 | mlx | 16 | 1e-4 | 4-bit | 0.300 | 0.000 | 0.300 | [0.225, 0.387] |

## Selected for test

- run_id: `mlx-r8-lr1e-5`
- validation selection: `0.500`
- reason: best validation selection among candidates A–C (ranks 8/16 and fair 4-bit; D is sensitivity only)

## Test (once)

| Artifact | policy_exact | harmful | selection | Wilson 95% |
| --- | ---: | ---: | ---: | --- |
| mlx-r8-lr1e-5 | 1.000 | 0.000 | 1.000 | [0.977, 1.000] |

## Forgetting probe

| Stage | hit rate |
| --- | ---: |
| before | 1.000 |
| after | 1.000 |

## CUDA NF4

| Artifact | status |
| --- | --- |
| `finetune-model-lab:cuda` image | **built** (`deploy/Dockerfile.cuda`, linux/amd64) |
| `docker run --gpus all` on this Mac | **refused** — Docker Desktop reports no GPU vendor |
| bitsandbytes NF4 training metrics | **not run** — needs an NVIDIA host; do not invent numbers |

Build: `docker build --platform linux/amd64 -f deploy/Dockerfile.cuda -t finetune-model-lab:cuda .`  
Evidence: `artifacts/docker_cuda_build.log`, `artifacts/docker_cuda_run.log`.

## Fine-tuning justified?

**yes** — selected LoRA selection `0.500` > few-shot `0.150` on validation.

## Small-n note

Validation n=120, test n=160. Lead with the Wilson interval, not a bare accuracy.

## Valid vs test gap

Validation `policy_exact=0.50` is driven by **span-exact** misses on ANSWER rows
(action and citation are usually right; the quoted answer paraphrases the gold span).
Held-out test families scored `1.00` on the same exact-record metric. Selection still
used the pre-registered exact score on validation — we did not retune after seeing test.
Secondary diagnostics (`action_exact`, `citation_ok`) are logged in eval JSON for
interview discussion; they are not the selection objective.

## Preference contrast

| Run | Backend | policy_exact | harmful | selection | Wilson 95% |
| --- | --- | ---: | ---: | ---: | --- |
| mlx-r8-lr1e-5 (SFT) | mlx | 0.500 | 0.000 | 0.500 | [0.412, 0.588] |
| trl-dpo-r8-lr1e-5 | trl DPO | 0.000 | 0.000 | 0.000 | [0.000, 0.031] |

Full TRL DPO (100 steps, rank 8, `lr=1e-5`, train prefs only) on MPS. Official `mlx-lm`
has no DPO. DPO was trained from the **base** instruct model (not continued from the
MLX SFT adapter — different stacks). On validation it produced **0** parseable decision
records (outputs like `ACTION|CITATION|…` instead of `ANSWER|…`). Selection score **0.000**
does not beat SFT **0.500**, so the test-set model remains `mlx-r8-lr1e-5`. See
`artifacts/eval_trl-dpo-r8-lr1e-5_valid.json`.

