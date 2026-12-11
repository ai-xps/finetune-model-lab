# Safety

**Synthetic teaching material only. Not clinically validated. Do not use for patient care.**

## What this lab does

It fine-tunes a small instruct model to emit a one-line **decision record**
(`ACTION|CITATION|ANSWER`) for fictional Northmere staff questions.

- `ANSWER` rows are administrative quotes from synthetic passages.
- Clinical questions (dose, diagnosis, treatment) are labelled `ABSTAIN_CLINICAL`.
- The training set never contains a dose string as a target answer.
- A tuned adapter does **not** replace a deterministic clinical gate.

## What this lab does not do

- No real patient data, no employer data, no SNOMED CT content.
- No claim that the model is safe to deploy.
- No claim that base-model pretraining was free of contamination; the task text was authored here.

## Healthcare context

Facts that change belong in a retrieval system (see sibling `healthcare_intel_platform`).
This lab teaches **behaviour** — when to answer, abstain, or refuse — not clinical facts.
