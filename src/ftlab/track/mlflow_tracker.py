from __future__ import annotations

from typing import Any


class MLflowTracker:
    def __init__(self, tracking_uri: str) -> None:
        import mlflow

        self._mlflow = mlflow
        mlflow.set_tracking_uri(tracking_uri)
        self._active = False

    def start_run(self, experiment: str, run_name: str, tags: dict[str, str] | None = None) -> str:
        self._mlflow.set_experiment(experiment)
        run = self._mlflow.start_run(run_name=run_name, tags=tags or {})
        self._active = True
        return run.info.run_id

    def log_params(self, params: dict[str, Any]) -> None:
        # MLflow wants strings / numbers; stringify complex values.
        clean = {k: (v if isinstance(v, (str, int, float, bool)) else str(v)) for k, v in params.items()}
        self._mlflow.log_params(clean)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        self._mlflow.log_metrics(metrics, step=step)

    def end_run(self) -> None:
        if self._active:
            self._mlflow.end_run()
            self._active = False
