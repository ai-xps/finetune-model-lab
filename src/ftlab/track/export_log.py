"""Commit-friendly markdown experiment log."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def append_experiment_log(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(
            "# Experiment log\n\n"
            "Committed evidence. Adapters and `mlruns/` are gitignored.\n\n",
            encoding="utf-8",
        )
    ts = entry.get("timestamp") or datetime.now(UTC).isoformat()
    lines = [
        f"## {entry.get('run_id', 'run')} — {ts}",
        "",
        f"- backend: `{entry.get('backend', '')}`",
        f"- status: `{entry.get('status', '')}`",
        f"- config_hash: `{entry.get('config_hash', '')}`",
        f"- dataset_hash: `{entry.get('dataset_hash', '')}`",
        f"- device: `{entry.get('device', '')}`",
        f"- detail: {entry.get('detail', '')}",
        "",
    ]
    metrics = entry.get("metrics") or {}
    if metrics:
        lines.append("Metrics:")
        lines.append("")
        lines.append("| key | value |")
        lines.append("| --- | --- |")
        for k, v in metrics.items():
            lines.append(f"| `{k}` | {v} |")
        lines.append("")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
