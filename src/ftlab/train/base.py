"""TrainBackend port — MLX local, TRL MPS, CUDA QLoRA."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TrainRequest:
    run_id: str
    model_id: str
    data_dir: Path
    adapter_path: Path
    rank: int
    learning_rate: float
    iters: int
    batch_size: int
    num_layers: int
    max_seq_length: int
    seed: int
    quantized: bool = False
    checkpoint_every: int = 100
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrainResult:
    run_id: str
    adapter_path: Path
    backend: str
    device: str
    peak_memory_gb: float | None
    checkpoints: list[Path]
    metrics: dict[str, Any]
    status: str  # completed | refused | smoke
    detail: str = ""


class TrainBackend(ABC):
    name: str

    @abstractmethod
    def train(self, request: TrainRequest) -> TrainResult:
        raise NotImplementedError
