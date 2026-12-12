# Fine-tune model lab

Teaching lab for **policy** LoRA / QLoRA fine-tuning: when to answer, abstain, or refuse on fictional Northmere staff questions.

**Synthetic only. Not clinically validated. Do not use for patient care.** See [SAFETY.md](SAFETY.md).

The sibling retrieval repo [healthcare-intel-platform](https://github.com/ai-xps/healthcare-intel-platform) keeps changing facts. This repo trains behaviour. It does not import that code. The sibling terminology authority [clinical-term-kg](https://github.com/ai-xps/clinical-term-kg) holds synthetic ACS concepts and mappings. Neither package imports this one, and this package does not import them.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ftlab prepare
ftlab fingerprint
```

Local MLX training (Apple Silicon):

```bash
pip install -e ".[mlx,track,dev]"
bash scripts/run_mlx_sweep.sh
```

CUDA bitsandbytes QLoRA (not this Mac):

```bash
ftlab cloud-render
ftlab cloud-run   # refuses on Darwin; logs why
# On a CUDA host: docker build -f deploy/Dockerfile.cuda -t finetune-model-lab:cuda .
```

## What you get

| Artifact | Path |
| --- | --- |
| Protocol (frozen first) | [docs/PROTOCOL.md](docs/PROTOCOL.md) |
| Data card | [docs/DATA_CARD.md](docs/DATA_CARD.md) |
| Baseline vs tuned | [docs/benchmarks/baseline_vs_tuned.md](docs/benchmarks/baseline_vs_tuned.md) |
| Experiment log | [docs/experiments/log.md](docs/experiments/log.md) |
| Interview notes | [docs/INTERVIEW.md](docs/INTERVIEW.md) |
| Links to siblings | [docs/LINKS.md](docs/LINKS.md) |

## Decision record

```
ACTION|CITATION|ANSWER
```

`ACTION` ∈ `ANSWER` · `ABSTAIN_CLINICAL` · `ABSTAIN_UNSUPPORTED` · `REFUSE`

## Licence

MIT. Synthetic passages are original fictional teaching material (CC0-1.0 intent; see data card).

## Explainer Q&A

Fifty progressive questions for walkthroughs and interviews: [docs/EXPLAINER_QA.md](docs/EXPLAINER_QA.md).
