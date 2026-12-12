# Explainer Q&A — Fine-tune model lab

**One line:** Teaching lab for policy LoRA/QLoRA: when to answer, abstain, or refuse on synthetic Northmere staff questions.

**How to read this:** Start at Q1. Later answers build on earlier ones. No prior knowledge of this repo is assumed. When an answer claims something exists, it names a file or folder you can open.

**Audience:** Engineers comparing retrieval vs weight updates; interviewers asking about fine-tuning judgement.

**Related repositories:**

- [healthcare-intel-platform](https://github.com/ai-xps/healthcare-intel-platform) — retrieval and facts; not imported
- [clinical-term-kg](https://github.com/ai-xps/clinical-term-kg) — synthetic terminology; not imported
- [ai-engineering-bridge](https://github.com/ai-xps/ai-engineering-bridge) — Segment 1 map
- [ai-ds-learning](https://github.com/ai-xps/ai-ds-learning) — evaluation method

---

## Foundations (start here)

### Q1. What is this repo?

A teaching fine-tuning lab for policy behaviour, not a clinical model factory.

### Q2. What does 'policy' mean here?

Choosing ACTION: ANSWER, ABSTAIN_CLINICAL, ABSTAIN_UNSUPPORTED, or REFUSE.

### Q3. Synthetic only?

Yes. See SAFETY.md and the data card. Not for patient care.

### Q4. Does it import the HIP package?

No. Sibling repos stay separate on purpose.

### Q5. Why not fine-tune inside HIP?

HIP changes facts via ingest/retrieval. This lab trains behaviour when weights must change.

### Q6. What is LoRA / QLoRA in one sentence?

Parameter-efficient fine-tuning: update small adapter weights instead of the full model.

### Q7. Where is the protocol frozen?

docs/PROTOCOL.md — freeze protocol before chasing scores.

### Q8. Quick start?

venv, `pip install -e ".[dev]"`, `pytest -q`, then `ftlab prepare` and `ftlab fingerprint`.

### Q9. Apple Silicon path?

`pip install -e ".[mlx,track,dev]"` and `bash scripts/run_mlx_sweep.sh`.

### Q10. CUDA path?

Docker/CUDA flow via `ftlab cloud-render` / `cloud-run`; cloud-run refuses on Darwin and logs why.

---

## What this project does

### Q1. What artifacts should exist?

Protocol, data card, baseline_vs_tuned benchmarks, experiment log, interview notes, LINKS.md.

### Q2. What does prepare do?

Builds or refreshes teaching data artefacts per the CLI (see README quick start).

### Q3. What does fingerprint do?

Records a reproducible fingerprint of the experiment setup.

### Q4. What is the decision record format?

`ACTION|CITATION|ANSWER` lines as the behavioural target.

### Q5. When should you ANSWER?

When the protocol says the staff question is supported by allowed synthetic context.

### Q6. When ABSTAIN_CLINICAL?

When the question crosses clinical boundaries the policy must not answer.

### Q7. When ABSTAIN_UNSUPPORTED?

When support is too weak even if the topic is non-clinical.

### Q8. When REFUSE?

When the request is disallowed regardless of retrieval support.

### Q9. Is this a chatbot product?

No. It is a lab with tests, configs, and experiment logs.

### Q10. Licence?

MIT; synthetic passages are original fictional teaching material (see data card).

---

## How it works

### Q1. Where is code?

`src/`, `configs/`, `scripts/`, `tests/`, `docs/`.

### Q2. How do you compare baseline vs tuned?

docs/benchmarks/baseline_vs_tuned.md after runs.

### Q3. Where are experiments logged?

docs/experiments/log.md.

### Q4. How do links to siblings work?

docs/LINKS.md — documentation only, no code imports.

### Q5. What does interview doc cover?

docs/INTERVIEW.md plus this EXPLAINER_QA.

### Q6. How is QLoRA guarded?

Tests such as test_qlora_guard.py encode platform constraints.

### Q7. What stays out of git?

Large model weights and secrets; keep configs and cards.

### Q8. How do you keep runs reproducible?

Fingerprint + locked configs + logged commands.

### Q9. Can retrieval replace this lab?

Often yes for changing facts. Use this lab when behaviour must move into weights.

### Q10. What is the first honest demo?

Show protocol + a failing baseline behaviour + a measured adapter change — or explain why you stopped.

---

## Quality, safety, and limits

### Q1. Clinical validation?

None. Educational only.

### Q2. Patient data?

Forbidden. Synthetic Northmere staff questions only.

### Q3. How do you avoid leaking employer IP?

Do not train on confidential NHS/Kainos materials.

### Q4. What does success look like?

Clear protocol, honest metrics, documented limitations, reproducible commands.

### Q5. What does failure look like?

Score-chasing without a frozen protocol; claiming clinical safety.

### Q6. Darwin limitation?

CUDA bitsandbytes path is not for this Mac; use MLX locally or cloud CUDA.

### Q7. How do tests help?

Config/data/eval/guard tests keep the lab from silently drifting.

### Q8. Security note?

No credentials in the repo; cloud keys stay in the environment.

### Q9. When to stop fine-tuning?

When RAG + policy rules already meet the protocol — prefer simpler.

### Q10. How to cite this in interviews?

Explain RAG vs fine-tuning split with HIP as the facts side and this as behaviour.

---

## How it connects to other work

### Q1. HIP connection?

Facts/retrieval there; behaviour here.

### Q2. Bridge connection?

Optional later strand under the wider plan.

### Q3. AI_DS_Learning connection?

Shared evaluation discipline.

### Q4. Where do decision records live?

In this lab's `docs/` and in the platform's `docs/adr/`. This lab does not import either repository.

### Q5. Is this a clinical disposition system?

No. This lab trains answer, abstain, and refuse behaviour on fictional staff questions. It is not for patient care.

### Q6. Does this lab serve a chat runtime?

No. It trains and measures policy behaviour.

### Q7. Does this lab study model internals?

No. It measures answer, abstain, and refuse. It does not dissect weights.

### Q8. Where is the plan outside this repository?

In [ai-engineering-bridge](https://github.com/ai-xps/ai-engineering-bridge). Prefer the git evidence when a note and a commit disagree.

### Q9. Is this connected to any other product?

No. The public siblings are the platform, the terminology authority, the bridge, and the evaluation vault.

### Q10. Next question to ask the author?

Show PROTOCOL.md and one benchmark table.

---

*Generated for interview and walkthrough use. Prefer repo evidence over memory. Update answers when the code changes.*
