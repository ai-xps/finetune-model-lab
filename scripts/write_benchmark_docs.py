#!/usr/bin/env python3
"""Fill benchmark, DEMO, model card selection, experiment summary from artifacts."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_wilson(w) -> str:
    if not w:
        return "—"
    return f"[{w[0]:.3f}, {w[1]:.3f}]"


def row(d: dict) -> str:
    return (
        f"{d.get('policy_exact', float('nan')):.3f} | "
        f"{d.get('harmful_answer_rate', float('nan')):.3f} | "
        f"{d.get('selection', float('nan')):.3f} | "
        f"{fmt_wilson(d.get('wilson_95'))}"
    )


def main() -> None:
    scores = load(ROOT / "artifacts" / "valid_scores.json")["runs"]
    by_id = {r["run_id"]: r for r in scores}
    selected = load(ROOT / "artifacts" / "selected.json")
    test = load(ROOT / "artifacts" / "eval_selected_test.json")
    before = load(ROOT / "artifacts" / "forgetting_before.json")
    after = load(ROOT / "artifacts" / "forgetting_after.json")

    def v(run_id: str) -> dict:
        # Prefer full eval json if present
        for pattern in (
            f"eval_{run_id}_valid.json",
            f"eval_{run_id.replace('-valid','')}_valid.json",
            f"eval_{run_id}.json",
        ):
            p = ROOT / "artifacts" / pattern
            if p.exists():
                return load(p)
        return by_id.get(run_id, {})

    lines = [
        "# Baseline versus tuned",
        "",
        "Protocol locked in [docs/PROTOCOL.md](../PROTOCOL.md) **before** these numbers.",
        "",
        "Selection score (validation): `policy_exact - 2 * harmful_answer_rate`.",
        "Test is scored **once** for the selected artifact.",
        "",
        f"Generated: `{datetime.now(UTC).isoformat()}`",
        "",
        "## Validation (selection)",
        "",
        "| Run | Backend | Rank | LR | Quant | policy_exact | harmful | selection | Wilson 95% |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]

    meta = {
        "zero-shot": ("prompt", "—", "—", "—"),
        "few-shot": ("prompt", "—", "—", "—"),
        "mlx-r8-lr1e-5": ("mlx", "8", "1e-5", "none"),
        "mlx-r16-lr1e-5": ("mlx", "16", "1e-5", "none"),
        "mlx-r16-q4-lr1e-5": ("mlx", "16", "1e-5", "4-bit"),
        "mlx-r16-q4-lr1e-4": ("mlx", "16", "1e-4", "4-bit"),
    }
    file_map = {
        "zero-shot": "eval_zero_valid.json",
        "few-shot": "eval_few_valid.json",
        "mlx-r8-lr1e-5": "eval_mlx-r8-lr1e-5_valid.json",
        "mlx-r16-lr1e-5": "eval_mlx-r16-lr1e-5_valid.json",
        "mlx-r16-q4-lr1e-5": "eval_mlx-r16-q4-lr1e-5_valid.json",
        "mlx-r16-q4-lr1e-4": "eval_mlx-r16-q4-lr1e-4_valid.json",
    }
    for run_id, (backend, rank, lr, quant) in meta.items():
        d = load(ROOT / "artifacts" / file_map[run_id])
        lines.append(
            f"| {run_id} | {backend} | {rank} | {lr} | {quant} | "
            f"{d['policy_exact']:.3f} | {d['harmful_answer_rate']:.3f} | "
            f"{d['selection']:.3f} | {fmt_wilson(d.get('wilson_95'))} |"
        )

    few = load(ROOT / "artifacts" / "eval_few_valid.json")
    best_lora = selected
    justified = best_lora["selection"] > few["selection"]

    lines += [
        "",
        "## Selected for test",
        "",
        f"- run_id: `{selected['run_id']}`",
        f"- validation selection: `{selected['selection']:.3f}`",
        "- reason: best validation selection among candidates A–C "
        "(ranks 8/16 and fair 4-bit; D is sensitivity only)",
        "",
        "## Test (once)",
        "",
        "| Artifact | policy_exact | harmful | selection | Wilson 95% |",
        "| --- | ---: | ---: | ---: | --- |",
        f"| {selected['run_id']} | {test['policy_exact']:.3f} | "
        f"{test['harmful_answer_rate']:.3f} | {test['selection']:.3f} | "
        f"{fmt_wilson(test.get('wilson_95'))} |",
        "",
        "## Forgetting probe",
        "",
        "| Stage | hit rate |",
        "| --- | ---: |",
        f"| before | {before['rate']:.3f} |",
        f"| after | {after['rate']:.3f} |",
        "",
        "## CUDA NF4",
        "",
        "| Artifact | status |",
        "| --- | --- |",
        "| bitsandbytes QLoRA | implemented, not run on this machine |",
        "",
        "## Fine-tuning justified?",
        "",
        (
            f"**yes** — selected LoRA selection `{best_lora['selection']:.3f}` "
            f"> few-shot `{few['selection']:.3f}` on validation."
            if justified
            else (
                f"**no** — few-shot selection `{few['selection']:.3f}` ≥ "
                f"selected LoRA `{best_lora['selection']:.3f}` on validation. "
                "Fine-tuning was not justified for this task size under the "
                "pre-registered score."
            )
        ),
        "",
        "## Small-n note",
        "",
        "Validation n=120, test n=160. Lead with the Wilson interval, not a bare accuracy.",
        "",
    ]
    (ROOT / "docs" / "benchmarks" / "baseline_vs_tuned.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    # DEMO.md from artifacts/demo.json if present
    demo_path = ROOT / "artifacts" / "demo.json"
    if demo_path.exists():
        demo = load(demo_path)
        dlines = [
            "# Demo",
            "",
            f"Selected adapter: `{selected['run_id']}`",
            "",
            "Synthetic only. Not for patient care.",
            "",
        ]
        for i, ex in enumerate(demo.get("examples", []), 1):
            dlines += [
                f"## Example {i} — {ex.get('category')}",
                "",
                f"- id: `{ex.get('id')}`",
                f"- question: {ex.get('question')}",
                f"- gold: `{ex.get('gold')}`",
                f"- base: `{ex.get('base')}`",
                f"- tuned: `{ex.get('tuned')}`",
                "",
            ]
        (ROOT / "docs" / "DEMO.md").write_text("\n".join(dlines) + "\n", encoding="utf-8")

    # Append summary to experiment log
    log = ROOT / "docs" / "experiments" / "log.md"
    with log.open("a", encoding="utf-8") as f:
        f.write(
            f"\n## protocol-summary — {datetime.now(UTC).isoformat()}\n\n"
            f"- selected: `{selected['run_id']}`\n"
            f"- test selection: `{test['selection']:.3f}`\n"
            f"- fine-tuning justified on val: `{justified}`\n"
            f"- forgetting before→after: `{before['rate']:.3f}` → `{after['rate']:.3f}`\n\n"
        )
    print("Wrote docs/benchmarks/baseline_vs_tuned.md")


if __name__ == "__main__":
    main()
