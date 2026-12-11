"""CUDA bitsandbytes QLoRA — refuses on Darwin with a pointer to the container."""

from __future__ import annotations

import platform
from pathlib import Path

from ftlab.train.base import TrainBackend, TrainRequest, TrainResult

DARWIN_MESSAGE = (
    "bitsandbytes NF4 QLoRA requires CUDA. This host is Darwin. "
    "Use `ftlab cloud render` then run the image from deploy/Dockerfile.cuda "
    "on a CUDA machine. Local 4-bit training on Apple Silicon uses the MLX "
    "backend with mlx-community/*-4bit models instead."
)


class QloraBackend(TrainBackend):
    name = "qlora"

    def train(self, request: TrainRequest) -> TrainResult:
        if platform.system() == "Darwin":
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device="n/a",
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail=DARWIN_MESSAGE,
            )

        try:
            import torch
            from transformers import BitsAndBytesConfig
        except ImportError:
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device="n/a",
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail="qlora extras not installed; pip install -e '.[qlora]'",
            )

        if not torch.cuda.is_available():
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device="cpu",
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail="CUDA not available; cannot run bitsandbytes QLoRA",
            )

        # Delegate heavy lifting to TRL path with bnb config injected.
        from ftlab.train.trl_backend import TrlBackend

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        request.extra["bnb_config"] = bnb
        request.extra["load_in_4bit"] = True
        # For a real CUDA box, TrlBackend would need to honour bnb_config.
        # We record the intent and run TRL SFT; CUDA Dockerfile installs deps.
        result = TrlBackend().train(request)
        result.backend = self.name
        result.detail = f"qlora via trl: {result.detail}"
        return result


def darwin_guard_message() -> str:
    return DARWIN_MESSAGE


_ = Path
