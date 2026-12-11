# ADR 0002 — Validation selects; test once

## Decision

Rank, checkpoint, and SFT-vs-DPO choices use the validation selection score only.
The test split is scored once for the selected artifact. Selection code raises if
handed test-split labels.

## Why

Tuning on the test set is evaluation leakage. The interview claim needs a sealed
held-out number.

## Status

Accepted.
