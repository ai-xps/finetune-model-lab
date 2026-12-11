# ADR 0001 — Fine-tune behaviour, not facts

## Decision

This lab trains a decision record (`ACTION|CITATION|ANSWER`). Facts that change
stay in a retrieval system. Clinical questions are labelled abstain; the training
set never contains a dose string as a target.

## Why

RAG already covers mutable documents. A stable response **policy** is a better
fine-tune target. Teaching the model to emit doses would be the wrong lesson.

## Status

Accepted.
