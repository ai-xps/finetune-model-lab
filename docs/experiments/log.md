# Experiment log

Committed evidence. Adapters and `mlruns/` are gitignored.

Runs are appended by `ftlab` after prepare / train / eval / cloud-run.
## cloud-qlora — 2026-12-11T15:57:17.267450+00:00

- backend: `qlora`
- status: `refused`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `3f620e67594af417`
- device: `Darwin-arm64`
- detail: host=Darwin arm64; CUDA QLoRA cannot run here. Manifest rendered for a CUDA host.

## smoke-mlx-r8 — 2026-12-11T19:03:55.835396+00:00

- backend: `mlx`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: mlx lora finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 115.93013978004456 |
| `quantized` | False |
| `rank` | 8 |
| `model_id` | Qwen/Qwen2.5-1.5B-Instruct |

## cloud-qlora — 2026-12-11T19:06:23.063866+00:00

- backend: `qlora`
- status: `refused`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `Darwin-arm64`
- detail: host=Darwin arm64; CUDA QLoRA cannot run here. Manifest rendered for a CUDA host.

## zero-valid — 2026-12-11T19:07:39.201580+00:00

- backend: `zero`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: zero on valid

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 0.0 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 0.0 |

## few-valid — 2026-12-11T19:08:47.947048+00:00

- backend: `few`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: few on valid

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 0.15 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 0.15 |

## mlx-r8-lr1e-5 — 2026-12-11T19:17:16.981761+00:00

- backend: `mlx`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: mlx lora finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 29.579071044921875 |
| `quantized` | False |
| `rank` | 8 |
| `model_id` | Qwen/Qwen2.5-1.5B-Instruct |

## qlora-darwin-guard — 2026-12-11T19:17:24.595632+00:00

- backend: `qlora`
- status: `refused`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `n/a`
- detail: bitsandbytes NF4 QLoRA requires CUDA. This host is Darwin. Use `ftlab cloud render` then run the image from deploy/Dockerfile.cuda on a CUDA machine. Local 4-bit training on Apple Silicon uses the MLX backend with mlx-community/*-4bit models instead.

## trl-smoke-sft — 2026-12-11T19:17:28.176452+00:00

- backend: `trl`
- status: `refused`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `n/a`
- detail: trl stack not installed; pip install -e '.[trl]'

## mlx-r8-lr1e-5-valid — 2026-12-11T19:17:34.810541+00:00

- backend: `adapter`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: adapter on valid

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 0.5 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 0.5 |

## trl-smoke-sft — 2026-12-11T19:17:39.423948+00:00

- backend: `trl`
- status: `refused`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `n/a`
- detail: trl stack not installed; pip install -e '.[trl]'

## mlx-r16-lr1e-5 — 2026-12-11T19:18:05.891057+00:00

- backend: `mlx`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: mlx lora finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 29.825472831726074 |
| `quantized` | False |
| `rank` | 16 |
| `model_id` | Qwen/Qwen2.5-1.5B-Instruct |

## mlx-r16-lr1e-5-valid — 2026-12-11T19:18:22.761547+00:00

- backend: `adapter`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: adapter on valid

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 0.5 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 0.5 |

## mlx-r16-q4-lr1e-5 — 2026-12-11T19:19:30.307920+00:00

- backend: `mlx`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: mlx lora finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 66.29432201385498 |
| `quantized` | True |
| `rank` | 16 |
| `model_id` | mlx-community/Qwen2.5-1.5B-Instruct-4bit |

## mlx-r16-q4-lr1e-5-valid — 2026-12-11T19:19:40.892106+00:00

- backend: `adapter`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: adapter on valid

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 0.5 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 0.5 |

## mlx-r16-q4-lr1e-4 — 2026-12-11T19:20:12.055239+00:00

- backend: `mlx`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: mlx lora finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 29.760653972625732 |
| `quantized` | True |
| `rank` | 16 |
| `model_id` | mlx-community/Qwen2.5-1.5B-Instruct-4bit |

## mlx-r16-q4-lr1e-4-valid — 2026-12-11T19:20:19.290855+00:00

- backend: `adapter`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: adapter on valid

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 0.3 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 0.3 |

## mlx-r8-lr1e-5-test — 2026-12-11T19:20:44.526085+00:00

- backend: `adapter`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: adapter on test

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 1.0 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 1.0 |


## protocol-summary — 2026-12-11T19:20:50.511789+00:00

- selected: `mlx-r8-lr1e-5`
- test selection: `1.000`
- fine-tuning justified on val: `True`
- forgetting before→after: `1.000` → `1.000`

## trl-smoke-sft — 2026-12-11T19:28:20.465038+00:00

- backend: `trl`
- status: `smoke`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: trl sft finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 8.491332054138184 |
| `mode` | sft |
| `smoke` | True |
| `device` | mps |
| `rank` | 8 |
| `platform` | Darwin |

## trl-smoke-dpo — 2026-12-11T22:03:36.484713+00:00

- backend: `trl`
- status: `smoke`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: trl dpo finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 15.067248106002808 |
| `mode` | dpo |
| `smoke` | True |
| `device` | mps |
| `beta` | 0.1 |

## trl-smoke-dpo — 2026-12-11T22:04:03.583068+00:00

- backend: `trl`
- status: `smoke`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: trl dpo finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 10.115069150924683 |
| `mode` | dpo |
| `smoke` | True |
| `device` | mps |
| `beta` | 0.1 |

## trl-smoke-sft — 2026-12-11T22:04:40.324904+00:00

- backend: `trl`
- status: `smoke`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: trl sft smoke finished

Metrics:

| key | value |
| --- | --- |
| `iters` | 5 |
| `rank` | 8 |

## trl-smoke-dpo — 2026-12-11T22:04:40.325284+00:00

- backend: `trl`
- status: `smoke`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: trl dpo smoke finished

Metrics:

| key | value |
| --- | --- |
| `iters` | 20 |
| `rank` | 8 |
| `beta` | 0.1 |

## trl-dpo-r8-lr1e-5 — 2026-12-11T22:10:39.594919+00:00

- backend: `trl`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: trl dpo finished

Metrics:

| key | value |
| --- | --- |
| `elapsed_sec` | 37.74144530296326 |
| `mode` | dpo |
| `smoke` | False |
| `device` | mps |
| `beta` | 0.1 |

## trl-dpo-r8-lr1e-5-valid — 2026-12-11T22:13:47.485388+00:00

- backend: `trl-dpo`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `mps`
- detail: dpo valid score

Metrics:

| key | value |
| --- | --- |
| `policy_exact` | 0.0 |
| `harmful_answer_rate` | 0.0 |
| `selection` | 0.0 |
| `action_exact` | 0.0 |

## cuda-qlora-docker-build — 2026-12-11T22:21:19.659032+00:00

- backend: `qlora`
- status: `completed`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `docker-amd64`
- detail: Image finetune-model-lab:cuda built successfully from deploy/Dockerfile.cuda

## cuda-qlora-docker-run — 2026-12-11T22:21:19.659359+00:00

- backend: `qlora`
- status: `refused`
- config_hash: `8f09377848f15a6a`
- dataset_hash: `f6cd2b57c03cafdb`
- device: `Darwin-arm64-docker`
- detail: docker run --gpus all failed: no known GPU vendor (Docker Desktop on Apple Silicon). Image built; NF4 metrics still require an NVIDIA host.

