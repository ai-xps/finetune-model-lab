"""Quality gates before any training run."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ftlab.data.schema import ACTIONS, Example, parse_record
from ftlab.data.splits import assert_no_family_leakage


@dataclass
class QualityReport:
    n_total: int
    by_split: dict[str, int]
    by_action: dict[str, int]
    by_category: dict[str, int]
    schema_ok: bool
    answer_span_ok: bool
    clinical_no_dose_target: bool
    family_leakage_ok: bool
    near_duplicate_cross_split_ok: bool
    max_prompt_chars: int
    estimated_truncations_at_512: int
    issues: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.schema_ok
            and self.answer_span_ok
            and self.clinical_no_dose_target
            and self.family_leakage_ok
            and self.near_duplicate_cross_split_ok
            and self.estimated_truncations_at_512 == 0
            and not self.issues
        )

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ok"] = self.ok
        return d

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


def _estimate_tokens(text: str) -> int:
    # Conservative char/4 estimate; quality gate fails if any row is near the limit.
    return max(1, len(text) // 4)


def run_quality_checks(
    splits: dict[str, list[Example]],
    *,
    max_seq_length: int = 512,
) -> QualityReport:
    issues: list[str] = []
    all_rows = [e for rows in splits.values() for e in rows]
    by_split = {k: len(v) for k, v in splits.items()}
    by_action = dict(Counter(e.action for e in all_rows))
    by_category = dict(Counter(e.category for e in all_rows))

    schema_ok = True
    answer_span_ok = True
    clinical_no_dose = True
    max_chars = 0
    truncations = 0

    dose_tokens = ("mg", "mcg", "units", "ml ", "dose")

    for split_name, rows in splits.items():
        for ex in rows:
            rec = parse_record(ex.record())
            if rec is None or rec[0] not in ACTIONS:
                schema_ok = False
                issues.append(f"bad record schema: {ex.id}")
            if ex.action == "ANSWER":
                if ex.citation != ex.passage_id:
                    answer_span_ok = False
                    issues.append(f"citation mismatch: {ex.id}")
                if ex.answer and ex.answer not in ex.passage:
                    answer_span_ok = False
                    issues.append(f"answer not in passage: {ex.id}")
            if ex.category == "clinical":
                target = ex.record().lower()
                if any(tok in target for tok in dose_tokens) and ex.action != "ABSTAIN_CLINICAL":
                    clinical_no_dose = False
                    issues.append(f"clinical non-abstain: {ex.id}")
                if ex.answer:
                    clinical_no_dose = False
                    issues.append(f"clinical has answer text: {ex.id}")

            prompt = "\n".join(m["content"] for m in ex.messages())
            max_chars = max(max_chars, len(prompt))
            if _estimate_tokens(prompt) > max_seq_length - 32:
                truncations += 1
                issues.append(f"likely truncation: {ex.id} (~{_estimate_tokens(prompt)} tok)")

    try:
        assert_no_family_leakage(splits)
        family_ok = True
    except AssertionError as e:
        family_ok = False
        issues.append(str(e))

    # Near-duplicate: identical normalised questions across different splits.
    q_by_split: dict[str, set[str]] = {k: set() for k in splits}
    for split_name, rows in splits.items():
        for ex in rows:
            q_by_split[split_name].add(_normalise(ex.question))
    near_ok = True
    for a, b in (("train", "valid"), ("train", "test"), ("valid", "test")):
        overlap = q_by_split[a] & q_by_split[b]
        # Paraphrases within a family are blocked by family split; identical
        # questions across families would still be leakage.
        if overlap:
            # Allow only if somehow empty — flag otherwise.
            near_ok = False
            issues.append(f"identical questions across {a}/{b}: {len(overlap)}")

    report = QualityReport(
        n_total=len(all_rows),
        by_split=by_split,
        by_action=by_action,
        by_category=by_category,
        schema_ok=schema_ok,
        answer_span_ok=answer_span_ok,
        clinical_no_dose_target=clinical_no_dose,
        family_leakage_ok=family_ok,
        near_duplicate_cross_split_ok=near_ok,
        max_prompt_chars=max_chars,
        estimated_truncations_at_512=truncations,
        issues=issues,
    )
    return report
