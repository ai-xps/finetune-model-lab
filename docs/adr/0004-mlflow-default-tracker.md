# ADR 0004 — MLflow as default tracker

## Decision

Experiment tracking defaults to a local MLflow file store (`mlruns/`, gitignored).
A committed markdown export lives at `docs/experiments/log.md`. Weights & Biases
is optional and stays off unless `WANDB_API_KEY` is set.

## Why

Reproducibility must not depend on a SaaS account. The markdown log is the
reviewable evidence in git.

## Status

Accepted.
