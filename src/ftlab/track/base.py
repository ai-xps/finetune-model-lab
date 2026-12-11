from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class Tracker(ABC):
    @abstractmethod
    def start_run(self, experiment: str, run_name: str, tags: dict[str, str] | None = None) -> str:
        raise NotImplementedError

    @abstractmethod
    def log_params(self, params: dict[str, Any]) -> None:
        raise NotImplementedError

    @abstractmethod
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        raise NotImplementedError

    @abstractmethod
    def end_run(self) -> None:
        raise NotImplementedError


class NullTracker(Tracker):
    """No-op when tracking extras are absent — still write committed markdown logs."""

    def start_run(self, experiment: str, run_name: str, tags: dict[str, str] | None = None) -> str:
        return run_name

    def log_params(self, params: dict[str, Any]) -> None:
        return None

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        return None

    def end_run(self) -> None:
        return None
