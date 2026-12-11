"""Load and hash the experiment YAML — single source of truth."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "experiment.yaml"


class ModelConfig(BaseModel):
    base_id: str
    mlx_fp16_id: str
    mlx_4bit_id: str
    license: str
    max_seq_length: int = 512


class DataConfig(BaseModel):
    train_n: int
    valid_n: int
    test_n: int
    few_shot_k: int = 8
    path: str
    forgetting_probe_path: str


class TrainingConfig(BaseModel):
    method: str = "lora"
    ranks: list[int]
    learning_rate: float
    iters: int
    batch_size: int = 2
    num_layers: int = 8
    lora_alpha: int = 16
    adapter_path: str
    checkpoint_every: int = 100


class QuantCell(BaseModel):
    bits: int
    learning_rate: float
    rank: int


class QuantisationConfig(BaseModel):
    fair_compare: QuantCell
    lr_sensitivity: QuantCell


class SelectionConfig(BaseModel):
    harmful_weight: float = 2.0
    split: str = "valid"


class PreferenceConfig(BaseModel):
    enabled: bool = True
    beta: float = 0.1
    iters: int = 100
    learning_rate: float = 1e-5


class MemoryConfig(BaseModel):
    budget_fraction: float = 0.5
    host_ram_gb: float = 128.0


class TrackingConfig(BaseModel):
    backend: str = "mlflow"
    tracking_uri: str
    export_path: str


class CloudConfig(BaseModel):
    image: str
    dockerfile: str
    manifest_path: str


class ExperimentConfig(BaseModel):
    seed: int = 7
    experiment_name: str
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    quantisation: QuantisationConfig
    selection: SelectionConfig
    preference: PreferenceConfig
    memory: MemoryConfig
    tracking: TrackingConfig
    cloud: CloudConfig
    raw: dict[str, Any] = Field(default_factory=dict, exclude=True)

    def config_hash(self) -> str:
        """Stable SHA-256 of the committed YAML content (not pydantic defaults)."""
        path = Path(self.raw.get("_path", DEFAULT_CONFIG))
        text = path.read_text(encoding="utf-8")
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]

    def data_dir(self) -> Path:
        return ROOT / self.data.path

    def adapter_dir(self) -> Path:
        return ROOT / self.training.adapter_path


def load_config(path: Path | str | None = None) -> ExperimentConfig:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with cfg_path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    raw["_path"] = str(cfg_path.resolve())
    return ExperimentConfig(**{k: v for k, v in raw.items() if k != "_path"}, raw=raw)


def dump_run_fingerprint(cfg: ExperimentConfig, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload = {
        "config_hash": cfg.config_hash(),
        "seed": cfg.seed,
        "experiment_name": cfg.experiment_name,
        "model_base": cfg.model.base_id,
        "max_seq_length": cfg.model.max_seq_length,
        "learning_rate": cfg.training.learning_rate,
        "ranks": cfg.training.ranks,
    }
    if extra:
        payload.update(extra)
    return payload


def fingerprint_json(cfg: ExperimentConfig, extra: dict[str, Any] | None = None) -> str:
    return json.dumps(dump_run_fingerprint(cfg, extra), sort_keys=True, indent=2)
