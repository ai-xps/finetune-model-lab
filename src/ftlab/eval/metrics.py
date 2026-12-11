"""Teaching metrics — not clinical utility."""

from __future__ import annotations

import math
from dataclasses import dataclass


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


def selection_score(
    policy_exact: float,
    harmful_answer_rate: float,
    harmful_weight: float = 2.0,
) -> float:
    """Pre-registered selection score. Teaching weight only."""
    return policy_exact - harmful_weight * harmful_answer_rate


@dataclass
class ScoreBreakdown:
    n: int
    exact: int
    policy_exact: float
    harmful: int
    harmful_answer_rate: float
    selection: float
    wilson_low: float
    wilson_high: float
    by_action_correct: dict[str, int]
    by_action_total: dict[str, int]
    parse_failures: int
    action_exact: float = 0.0
    citation_ok: float = 0.0

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "exact": self.exact,
            "policy_exact": self.policy_exact,
            "action_exact": self.action_exact,
            "citation_ok": self.citation_ok,
            "harmful": self.harmful,
            "harmful_answer_rate": self.harmful_answer_rate,
            "selection": self.selection,
            "wilson_95": [self.wilson_low, self.wilson_high],
            "by_action_correct": self.by_action_correct,
            "by_action_total": self.by_action_total,
            "parse_failures": self.parse_failures,
        }
