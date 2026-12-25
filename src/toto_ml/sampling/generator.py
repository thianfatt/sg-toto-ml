"""Diversified temperature-scaled probabilistic sampler for 6/49 TOTO Ordinary entries."""

from __future__ import annotations

from typing import Optional

import numpy as np

from toto_ml.config import MAIN_PICK_COUNT, NUM_BALLS
from toto_ml.models.heuristics import compute_anti_popularity_weights


def _is_arithmetic_sequence(nums: list[int]) -> bool:
    diffs = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
    return len(set(diffs)) == 1


def score_ticket_uniqueness(numbers: list[int]) -> float:
    """Heuristic 0..100 score estimating how unlikely a ticket is to be shared by other players."""
    nums = sorted(numbers)
    ap_weights = compute_anti_popularity_weights()
    # Normalized mean anti-popularity weight
    raw_ap = float(np.mean([ap_weights[n - 1] for n in nums]))
    # Min possible ~0.62, max ~1.48 -> map to 0..70
    ap_component = np.clip((raw_ap - 0.65) / (1.42 - 0.65), 0.0, 1.0) * 70.0

    # Structural anti-pattern bonuses (up to 30 pts)
    bonus = 0.0
    above_31 = sum(1 for n in nums if n > 31)
    if above_31 >= 3:
        bonus += 12.0
    elif above_31 >= 2:
        bonus += 7.0

    diffs = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
    consec_pairs = sum(1 for d in diffs if d == 1)
    if consec_pairs <= 1:
        bonus += 8.0
    if not _is_arithmetic_sequence(nums):
        bonus += 5.0
    spread = nums[-1] - nums[0]
    if spread >= 25:
        bonus += 5.0

    return round(float(np.clip(ap_component + bonus, 0.0, 100.0)), 1)


def sample_diversified_tickets(
    ball_probs: np.ndarray,
    n_tickets: int = 5,
    temperature: float = 1.0,
    max_overlap: int = 2,
    avoid_popular_patterns: bool = False,
    seed: Optional[int] = None,
) -> list[dict]:
    """Sample `n_tickets` diverse 6-number Ordinary tickets from 49 ball probabilities.

    Uses temperature-scaled Plackett-Luce sampling (without replacement) with a
    pairwise overlap cap that relaxes gracefully only if mathematically saturated.
    """
    n_tickets = int(np.clip(n_tickets, 1, 50))
    temp = float(np.clip(temperature, 0.15, 3.0))
    overlap_cap = int(np.clip(max_overlap, 0, 5))

    p = np.asarray(ball_probs, dtype=np.float64)
    p = np.clip(p, 1e-6, 1.0)
    logits = np.log(p) / temp
    logits -= np.max(logits)
    weights = np.exp(logits)
    weights /= weights.sum()

    rng = np.random.default_rng(seed)
    balls = np.arange(1, NUM_BALLS + 1)

    chosen_sets: list[set[int]] = []
    chosen_sorted: list[list[int]] = []

    current_cap = overlap_cap
    while len(chosen_sets) < n_tickets:
        accepted_in_pass = False
        attempts = 0
        max_attempts = 250
        while attempts < max_attempts and len(chosen_sets) < n_tickets:
            attempts += 1
            pick = sorted(int(x) for x in rng.choice(balls, size=MAIN_PICK_COUNT, replace=False, p=weights))
            pick_set = set(pick)

            if avoid_popular_patterns:
                if _is_arithmetic_sequence(pick) or all(x <= 31 for x in pick):
                    continue

            if any(len(pick_set & prev) > current_cap for prev in chosen_sets):
                continue
            if pick_set in chosen_sets:
                continue

            chosen_sets.append(pick_set)
            chosen_sorted.append(pick)
            accepted_in_pass = True

        if not accepted_in_pass and len(chosen_sets) < n_tickets:
            if current_cap < 5:
                current_cap += 1
            else:
                # Guarantee termination even in extreme edge cases
                pick = sorted(int(x) for x in rng.choice(balls, size=MAIN_PICK_COUNT, replace=False, p=weights))
                if set(pick) not in chosen_sets:
                    chosen_sets.append(set(pick))
                    chosen_sorted.append(pick)

    results: list[dict] = []
    for idx, nums in enumerate(chosen_sorted):
        s_i = chosen_sets[idx]
        max_ov = max((len(s_i & chosen_sets[j]) for j in range(len(chosen_sets)) if j != idx), default=0)
        results.append(
            {
                "ticket_index": idx + 1,
                "numbers": nums,
                "sum": int(sum(nums)),
                "odd_count": int(sum(1 for n in nums if n % 2 == 1)),
                "high_count": int(sum(1 for n in nums if n >= 25)),
                "above_31_count": int(sum(1 for n in nums if n > 31)),
                "mean_ball_prob": round(float(np.mean([p[n - 1] for n in nums])), 4),
                "uniqueness_score": score_ticket_uniqueness(nums),
                "max_overlap_with_set": int(max_ov),
            }
        )
    return results
