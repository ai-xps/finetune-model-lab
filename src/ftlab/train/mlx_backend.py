"""MLX LoRA / QLoRA backend for Apple Silicon."""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import yaml

from ftlab.train.base import TrainBackend, TrainRequest, TrainResult


class MlxBackend(TrainBackend):
    name = "mlx"

    def train(self, request: TrainRequest) -> TrainResult:
        if platform.system() != "Darwin":
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device="n/a",
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail="MLX backend is for Apple Silicon Darwin hosts",
            )
        try:
            import mlx_lm  # noqa: F401
        except ImportError:
            return TrainResult(
                run_id=request.run_id,
                adapter_path=request.adapter_path,
                backend=self.name,
                device="mps",
                peak_memory_gb=None,
                checkpoints=[],
                metrics={},
                status="refused",
                detail="mlx-lm not installed; pip install -e '.[mlx]'",
            )

        request.adapter_path.mkdir(parents=True, exist_ok=True)
        data_path = request.data_dir / "mlx"
        if not (data_path / "train.jsonl").exists():
            data_path = request.data_dir

        # mlx-lm uses `scale` (not PEFT alpha). Default in CONFIG_DEFAULTS is 20.0.
        scale = float(request.extra.get("lora_scale", request.extra.get("lora_alpha", 20.0)))
        full_cfg = {
            "model": request.model_id,
            "train": True,
            "data": str(data_path),
            "adapter_path": str(request.adapter_path),
            "batch_size": request.batch_size,
            "num_layers": request.num_layers,
            "iters": request.iters,
            "learning_rate": request.learning_rate,
            "max_seq_length": request.max_seq_length,
            "save_every": request.checkpoint_every,
            "seed": request.seed,
            "fine_tune_type": "lora",
            "mask_prompt": True,
            "grad_checkpoint": True,
            "lora_parameters": {
                "rank": request.rank,
                "scale": scale,
                "dropout": 0.0,
            },
        }
        full_cfg_path = request.adapter_path / "train_config.yaml"
        full_cfg_path.write_text(yaml.dump(full_cfg), encoding="utf-8")

        t0 = time.time()
        cmd = [sys.executable, "-m", "mlx_lm", "lora", "--config", str(full_cfg_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        (request.adapter_path / "train_stdout.log").write_text(proc.stdout or "", encoding="utf-8")
        (request.adapter_path / "train_stderr.log").write_text(proc.stderr or "", encoding="utf-8")
        if proc.returncode != 0:
            # Fallback: older entry point python -m mlx_lm.lora
            cmd2 = [sys.executable, "-m", "mlx_lm.lora", "--config", str(full_cfg_path)]
            proc = subprocess.run(cmd2, capture_output=True, text=True, check=False)
            (request.adapter_path / "train_stdout.log").write_text(proc.stdout or "", encoding="utf-8")
            (request.adapter_path / "train_stderr.log").write_text(proc.stderr or "", encoding="utf-8")
            if proc.returncode != 0:
                return TrainResult(
                    run_id=request.run_id,
                    adapter_path=request.adapter_path,
                    backend=self.name,
                    device="mps",
                    peak_memory_gb=None,
                    checkpoints=[],
                    metrics={"returncode": proc.returncode},
                    status="refused",
                    detail=(proc.stderr or proc.stdout or "mlx_lm lora failed")[-2000:],
                )

        elapsed = time.time() - t0
        checkpoints = sorted(request.adapter_path.glob("**/*adapters*.safetensors"))
        if not checkpoints:
            checkpoints = sorted(request.adapter_path.glob("**/*.safetensors"))
        meta = {
            "elapsed_sec": elapsed,
            "quantized": request.quantized,
            "rank": request.rank,
            "model_id": request.model_id,
        }
        (request.adapter_path / "ftlab_result.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        return TrainResult(
            run_id=request.run_id,
            adapter_path=request.adapter_path,
            backend=self.name,
            device="mps",
            peak_memory_gb=None,
            checkpoints=checkpoints,
            metrics=meta,
            status="completed",
            detail="mlx lora finished",
        )


_ = Path
