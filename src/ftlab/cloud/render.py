from __future__ import annotations

import platform
from pathlib import Path

import yaml

from ftlab.config import ROOT, ExperimentConfig, load_config


def render_cloud_job(cfg: ExperimentConfig | None = None, out: Path | None = None) -> Path:
    cfg = cfg or load_config()
    out = out or (ROOT / cfg.cloud.manifest_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "apiVersion": "ftlab/v1",
        "kind": "CudaQLoRAJob",
        "metadata": {
            "name": cfg.experiment_name,
            "config_hash": cfg.config_hash(),
        },
        "spec": {
            "image": cfg.cloud.image,
            "dockerfile": cfg.cloud.dockerfile,
            "model": cfg.model.base_id,
            "data_path": cfg.data.path,
            "rank": cfg.quantisation.fair_compare.rank,
            "learning_rate": cfg.quantisation.fair_compare.learning_rate,
            "bits": cfg.quantisation.fair_compare.bits,
            "iters": cfg.training.iters,
            "seed": cfg.seed,
            "command": [
                "ftlab",
                "train",
                "--backend",
                "qlora",
                "--rank",
                str(cfg.quantisation.fair_compare.rank),
                "--lr",
                str(cfg.quantisation.fair_compare.learning_rate),
            ],
        },
        "notes": (
            "bitsandbytes NF4 QLoRA. Do not fabricate metrics on Darwin. "
            "Build with deploy/Dockerfile.cuda on a CUDA host."
        ),
    }
    out.write_text(yaml.dump(manifest, sort_keys=False), encoding="utf-8")
    return out


def refuse_cloud_run(cfg: ExperimentConfig | None = None) -> dict[str, str]:
    cfg = cfg or load_config()
    if platform.system() == "Darwin":
        return {
            "status": "refused",
            "reason": (
                f"host={platform.system()} {platform.machine()}; "
                "CUDA QLoRA cannot run here. Manifest rendered for a CUDA host."
            ),
            "manifest": str(ROOT / cfg.cloud.manifest_path),
        }
    return {
        "status": "ready",
        "reason": "non-Darwin host — invoke container runtime separately",
        "manifest": str(ROOT / cfg.cloud.manifest_path),
    }
