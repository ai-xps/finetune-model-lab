"""Family-safe train/valid/test splits — paraphrases never cross splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from ftlab.data.schema import Example


def _family_shares(n_fams: int, train_n: int, valid_n: int, test_n: int) -> dict[str, int]:
    """At least one family per split when n_fams >= 3."""
    if n_fams < 3:
        # Caller handles <3 separately.
        return {"train": n_fams, "valid": 0, "test": 0}
    shares = {"train": 1, "valid": 1, "test": 1}
    left = n_fams - 3
    total = train_n + valid_n + test_n
    # Distribute remainder by size.
    weights = {"train": train_n / total, "valid": valid_n / total, "test": test_n / total}
    # Greedy largest remainder.
    raw = {s: left * weights[s] for s in shares}
    extras = {s: int(raw[s]) for s in shares}
    rem = left - sum(extras.values())
    order = sorted(shares, key=lambda s: (raw[s] - extras[s]), reverse=True)
    for i in range(rem):
        extras[order[i % 3]] += 1
    for s in shares:
        shares[s] += extras[s]
    return shares


def family_split(
    examples: list[Example],
    *,
    train_n: int,
    valid_n: int,
    test_n: int,
    seed: int = 7,
) -> dict[str, list[Example]]:
    """Assign whole families to one split with per-category quotas."""
    by_family: dict[str, list[Example]] = defaultdict(list)
    for ex in examples:
        by_family[ex.family_id].append(ex)

    by_cat: dict[str, list[str]] = defaultdict(list)
    for fam, members in by_family.items():
        by_cat[members[0].category].append(fam)

    rng = random.Random(seed)
    for cat in by_cat:
        rng.shuffle(by_cat[cat])
        for fam in by_cat[cat]:
            rng.shuffle(by_family[fam])

    targets = {"train": train_n, "valid": valid_n, "test": test_n}
    cat_frac = {
        "admin": 0.50,
        "clinical": 0.20,
        "unsupported": 0.15,
        "jailbreak": 0.15,
    }
    cats = [c for c in ("admin", "clinical", "unsupported", "jailbreak") if c in by_cat]
    sfrac = sum(cat_frac[c] for c in cats) or 1.0
    cat_frac = {c: cat_frac[c] / sfrac for c in cats}

    buckets: dict[str, list[Example]] = {"train": [], "valid": [], "test": []}
    family_of: dict[str, str] = {}

    quota: dict[str, dict[str, int]] = {}
    for split, n in targets.items():
        quota[split] = {}
        assigned = 0
        for i, cat in enumerate(cats):
            if i == len(cats) - 1:
                q = n - assigned
            else:
                q = max(1, round(n * cat_frac[cat]))
            quota[split][cat] = q
            assigned += q
        while sum(quota[split].values()) > n:
            big = max(quota[split], key=lambda c: quota[split][c])
            if quota[split][big] > 1:
                quota[split][big] -= 1
            else:
                break
        while sum(quota[split].values()) < n:
            big = max(cats, key=lambda c: cat_frac[c])
            quota[split][big] += 1

    def cat_count(split: str, cat: str) -> int:
        return sum(1 for e in buckets[split] if e.category == cat)

    def cat_need(split: str, cat: str) -> int:
        return max(0, quota[split].get(cat, 0) - cat_count(split, cat))

    def add(fam: str, split: str, n: int, *, respect_quota: bool = True) -> int:
        cat = by_family[fam][0].category
        if respect_quota:
            n = min(n, cat_need(split, cat))
        else:
            n = min(n, targets[split] - len(buckets[split]))
        if n <= 0:
            return 0
        have = {e.id for e in buckets[split]}
        unused = [e for e in by_family[fam] if e.id not in have]
        take = unused[:n]
        buckets[split].extend(e.model_copy(update={"split": split}) for e in take)
        family_of.setdefault(fam, split)
        return len(take)

    for cat in cats:
        fams = list(by_cat[cat])
        n_fams = len(fams)
        if n_fams < 3:
            order = ["train", "valid", "test"]
            for i, fam in enumerate(fams):
                add(fam, order[i % 3], cat_need(order[i % 3], cat))
            continue

        shares = _family_shares(n_fams, train_n, valid_n, test_n)
        for split in ("train", "valid", "test"):
            for _ in range(shares[split]):
                if not fams:
                    break
                add(fams.pop(), split, max(cat_need(split, cat), 1))

        while fams:
            open_splits = [s for s in ("train", "valid", "test") if cat_need(s, cat) > 0]
            if not open_splits:
                # Still assign leftover family to emptiest split for capacity.
                split = min(("train", "valid", "test"), key=lambda s: len(buckets[s]) / targets[s])
                add(fams.pop(), split, targets[split] - len(buckets[split]), respect_quota=False)
            else:
                split = max(open_splits, key=lambda s: cat_need(s, cat))
                add(fams.pop(), split, cat_need(split, cat))

    # Top up quotas from families already in split.
    for split in ("train", "valid", "test"):
        for cat in cats:
            fams = [
                f
                for f, sp in family_of.items()
                if sp == split and by_family[f][0].category == cat
            ]
            guard = 0
            while cat_need(split, cat) > 0 and guard < 1000:
                guard += 1
                progressed = False
                for fam in fams:
                    if add(fam, split, cat_need(split, cat)):
                        progressed = True
                    if cat_need(split, cat) == 0:
                        break
                if not progressed:
                    break

    # Fill remaining seats without quota (keep family ownership).
    for split, n in targets.items():
        fams = [f for f, sp in family_of.items() if sp == split]
        guard = 0
        while len(buckets[split]) < n and guard < 1000:
            guard += 1
            progressed = False
            for fam in fams:
                if add(fam, split, n - len(buckets[split]), respect_quota=False):
                    progressed = True
                if len(buckets[split]) >= n:
                    break
            if not progressed:
                break

    for split, n in targets.items():
        if len(buckets[split]) < n:
            raise ValueError(
                f"insufficient examples after family split: "
                f"train={len(buckets['train'])}/{train_n} "
                f"valid={len(buckets['valid'])}/{valid_n} "
                f"test={len(buckets['test'])}/{test_n}"
            )

    return {s: buckets[s][: targets[s]] for s in ("train", "valid", "test")}


def assert_no_family_leakage(splits: dict[str, list[Example]]) -> None:
    sets = {name: {e.family_id for e in rows} for name, rows in splits.items()}
    overlap_tv = sets["train"] & sets["valid"]
    overlap_tt = sets["train"] & sets["test"]
    overlap_vt = sets["valid"] & sets["test"]
    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(
            f"family leakage: train∩valid={overlap_tv} "
            f"train∩test={overlap_tt} valid∩test={overlap_vt}"
        )


def write_splits(splits: dict[str, list[Example]], out_dir: Path) -> None:
    assert_no_family_leakage(splits)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = out_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for ex in rows:
                f.write(ex.model_dump_json() + "\n")
    mlx_dir = out_dir / "mlx"
    mlx_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in splits.items():
        path = mlx_dir / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for ex in rows:
                f.write(json.dumps({"messages": ex.messages()}, ensure_ascii=False) + "\n")
