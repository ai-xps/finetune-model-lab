# ADR 0003 — MLX local; CUDA cloud

## Decision

Headline training runs use Apple MLX on this Mac. `bitsandbytes` NF4 QLoRA lives
in `deploy/Dockerfile.cuda` and is rendered by `ftlab cloud render`.
`ftlab cloud run` refuses on Darwin and logs the reason. Local 4-bit work uses
MLX quantized models, not bitsandbytes.

## Why

bitsandbytes needs CUDA. Fabricating CUDA metrics on a Mac would break honesty.
MLX is the executable local path; the container is the portable CUDA counterpart.

## Status

Accepted.
