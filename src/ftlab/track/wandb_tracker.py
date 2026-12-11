from __future__ import annotations

import os
from typing import Any


class WandbTracker:
    """Optional. Off unless WANDB_API_KEY is present."""

    def __init__(self) -> None:
        if not os.environ.get("WANDB_API_KEY"):
            raise ImportError("WANDB_API_KEY not set — refusing wandb tracker")
        import wandb

        self._wandb = wandb
        self._run = None

    def start_run(self, experiment: str, run_name: str, tags: dict[str, str] | None = None) -> str:
        self._run = self._wandb.init(project=experiment, name=run_name, tags=list((tags or {}).values()))
        return self._run.id

    def log_params(self, params: dict[str, Any]) -> None:
        if self._run:
            self._wandb.config.update(params)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self._run:
            self._wandb.log(metrics, step=step)

    def end_run(self) -> None:
        if self._run:
            self._wandb.finish()
            self._run = None
