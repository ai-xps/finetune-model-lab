"""Experiment tracking port — MLflow default, W&B optional."""

from ftlab.track.base import NullTracker, Tracker
from ftlab.track.mlflow_tracker import MLflowTracker

__all__ = ["MLflowTracker", "NullTracker", "Tracker", "build_tracker"]


def build_tracker(backend: str, tracking_uri: str) -> Tracker:
    if backend == "mlflow":
        try:
            return MLflowTracker(tracking_uri)
        except ImportError:
            return NullTracker()
    if backend == "wandb":
        try:
            from ftlab.track.wandb_tracker import WandbTracker

            return WandbTracker()
        except ImportError:
            return NullTracker()
    return NullTracker()
