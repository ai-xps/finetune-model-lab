"""Few-shot baseline using train rows only."""

from __future__ import annotations

from ftlab.data.schema import Example


def pick_few_shot_examples(
    train: list[Example],
    k: int,
    *,
    seed: int = 7,
    forbidden_ids: set[str] | None = None,
) -> list[Example]:
    """Select k train examples. Raises if any id is in forbidden_ids (valid/test)."""
    forbidden_ids = forbidden_ids or set()
    # Stable order by id then take stratified-ish by category.
    by_cat: dict[str, list[Example]] = {}
    for ex in sorted(train, key=lambda e: e.id):
        if ex.id in forbidden_ids:
            raise ValueError(f"train example id {ex.id} is in forbidden set")
        by_cat.setdefault(ex.category, []).append(ex)

    order = ["admin", "clinical", "unsupported", "jailbreak"]
    picked: list[Example] = []
    idx = 0
    while len(picked) < k:
        progressed = False
        for cat in order:
            bucket = by_cat.get(cat, [])
            if idx < len(bucket):
                picked.append(bucket[idx])
                progressed = True
                if len(picked) >= k:
                    break
        if not progressed:
            break
        idx += 1

    if len(picked) < k:
        # Fill from remaining train
        have = {e.id for e in picked}
        for ex in sorted(train, key=lambda e: e.id):
            if ex.id not in have:
                picked.append(ex)
            if len(picked) >= k:
                break

    for ex in picked:
        if ex.id in forbidden_ids:
            raise ValueError(f"few-shot leaked forbidden id {ex.id}")
    return picked[:k]


def build_few_shot_prompt(demos: list[Example], target: Example) -> list[dict[str, str]]:
    """Chat messages: system + interleaved demo user/assistant + target user."""
    messages: list[dict[str, str]] = [{"role": "system", "content": target.system_prompt}]
    for d in demos:
        user = d.messages()[1]["content"]
        messages.append({"role": "user", "content": user})
        messages.append({"role": "assistant", "content": d.record()})
    messages.append({"role": "user", "content": target.messages()[1]["content"]})
    return messages


def assert_few_shot_isolation(
    demos: list[Example],
    valid: list[Example],
    test: list[Example],
) -> None:
    forbidden = {e.id for e in valid} | {e.id for e in test}
    leaked = [d.id for d in demos if d.id in forbidden]
    if leaked:
        raise AssertionError(f"few-shot demos include valid/test ids: {leaked}")
