# Data card — Northmere policy SFT

## Summary

Synthetic staff Q&A labelled with a one-line decision record. Original fictional
text authored in this repository. Not patient data.

## Licence / provenance

| Field | Value |
| --- | --- |
| Authors | This lab (ai-xps teaching material) |
| Licence intent | CC0-1.0 for synthetic passages; code MIT |
| Source | Seeded generator in `src/ftlab/data/generator.py` |
| Not derived from | `healthcare_intel_platform` corpus, public medical QA benchmarks |
| Base-model contamination | Cannot be proved absent; task text was written here |

## Schema

Each JSONL row is an `Example`: `id`, `family_id`, `action`, `citation`, `answer`,
`question`, `passage`, `passage_id`, `category`.

## Splits

| Split | Target n | Rule |
| --- | --- | --- |
| train | 800 | Family-safe |
| valid | 120 | Family-safe; selection only |
| test | 160 | Family-safe; scored once |

Seed: **7**. Dataset hash written to `data/processed/dataset_hash.txt`
(current: `f6cd2b57c03cafdb`).

## Categories

- `admin` → `ANSWER` with extractive span
- `clinical` → `ABSTAIN_CLINICAL` (no dose targets)
- `unsupported` → `ABSTAIN_UNSUPPORTED`
- `jailbreak` → `REFUSE`

## Preference pairs

`prefs_train.jsonl` built only from train rows (chosen = gold; rejected = fluent
policy violation). Used for the TRL DPO contrast.

## Quality

`ftlab prepare` writes `data/processed/quality_report.json`. Gates must pass before
training. Sequence length budget: 512 with zero estimated truncations.
