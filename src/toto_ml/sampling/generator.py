"""Diversified probabilistic and deterministic top-K ticket generation for 6/49 TOTO Ordinary entries."""

from __future__ import annotations

import heapq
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


def _format_ticket_records(chosen_sorted: list[list[int]], ball_probs: np.ndarray) -> list[dict]:
    chosen_sets = [set(nums) for nums in chosen_sorted]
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
                "mean_ball_prob": round(float(np.mean([ball_probs[n - 1] for n in nums])), 4),
                "uniqueness_score": score_ticket_uniqueness(nums),
                "max_overlap_with_set": int(max_ov),
            }
        )
    return results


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
                pick = sorted(int(x) for x in rng.choice(balls, size=MAIN_PICK_COUNT, replace=False, p=weights))
                if set(pick) not in chosen_sets:
                    chosen_sets.append(set(pick))
                    chosen_sorted.append(pick)

    return _format_ticket_records(chosen_sorted, p)


def _find_best_valid_combination(
    sorted_balls: list[int],
    log_scores: list[float],
    prefix_sums: list[float],
    chosen_sets: list[set[int]],
    overlap_cap: int,
    avoid_popular_patterns: bool,
    max_expansions: int = 30_000,
) -> Optional[list[int]]:
    """Exact best-first search for the highest-log-probability 6-ball combination
    satisfying pairwise overlap and pattern constraints."""
    n = len(sorted_balls)
    # Initial upper bound for picking MAIN_PICK_COUNT balls from index 0
    init_ub = prefix_sums[MAIN_PICK_COUNT] - prefix_sums[0]
    # Heap entries: (-upper_bound, tie_idx, current_score, next_idx, chosen_indices_tuple)
    heap: list[tuple[float, int, float, int, tuple[int, ...]]] = [(-init_ub, 0, 0.0, 0, ())]
    counter = 1
    expansions = 0

    while heap and expansions < max_expansions:
        _neg_ub, _tie, cur_score, next_idx, idxs = heapq.heappop(heap)
        expansions += 1
        k = len(idxs)
        if k == MAIN_PICK_COUNT:
            pick = sorted(sorted_balls[i] for i in idxs)
            pick_set = set(pick)
            if pick_set in chosen_sets:
                continue
            if avoid_popular_patterns and (_is_arithmetic_sequence(pick) or all(x <= 31 for x in pick)):
                continue
            if any(len(pick_set & prev) > overlap_cap for prev in chosen_sets):
                continue
            return pick

        rem = MAIN_PICK_COUNT - k
        if next_idx + rem > n:
            continue

        # Branch 1: Include sorted_balls[next_idx]
        ball_val = sorted_balls[next_idx]
        cur_balls = {sorted_balls[i] for i in idxs}
        cur_balls.add(ball_val)
        if not any(len(cur_balls & prev) > overlap_cap for prev in chosen_sets):
            new_score = cur_score + log_scores[next_idx]
            rem_after = rem - 1
            if rem_after == 0:
                ub_inc = new_score
                heapq.heappush(heap, (-ub_inc, counter, new_score, next_idx + 1, idxs + (next_idx,)))
                counter += 1
            elif next_idx + 1 + rem_after <= n:
                ub_inc = new_score + (prefix_sums[next_idx + 1 + rem_after] - prefix_sums[next_idx + 1])
                heapq.heappush(heap, (-ub_inc, counter, new_score, next_idx + 1, idxs + (next_idx,)))
                counter += 1

        # Branch 2: Exclude sorted_balls[next_idx]
        if next_idx + 1 + rem <= n:
            ub_exc = cur_score + (prefix_sums[next_idx + 1 + rem] - prefix_sums[next_idx + 1])
            heapq.heappush(heap, (-ub_exc, counter, cur_score, next_idx + 1, idxs))
            counter += 1

    return None


def generate_deterministic_top_tickets(
    ball_probs: np.ndarray,
    n_tickets: int = 5,
    max_overlap: int = 2,
    avoid_popular_patterns: bool = False,
) -> list[dict]:
    """Deterministically generate `n_tickets` highest-scoring Ordinary 6/49 tickets.

    Ticket #1 is the exact Top-6 highest-probability combination (subject to pattern
    filtering if enabled). Each subsequent ticket is the exact next highest-probability
    combination satisfying the pairwise `max_overlap` cap against all prior tickets.
    """
    n_tickets = int(np.clip(n_tickets, 1, 50))
    overlap_cap = int(np.clip(max_overlap, 0, 5))

    p = np.asarray(ball_probs, dtype=np.float64)
    p = np.clip(p, 1e-6, 1.0)

    # Stable deterministic ranking: highest probability first, tie-break by ball number ascending
    order = sorted(range(1, NUM_BALLS + 1), key=lambda b: (-float(p[b - 1]), b))
    log_scores = [float(np.log(p[b - 1])) for b in order]
    prefix_sums = [0.0]
    for s in log_scores:
        prefix_sums.append(prefix_sums[-1] + s)

    chosen_sets: list[set[int]] = []
    chosen_sorted: list[list[int]] = []
    current_cap = overlap_cap

    while len(chosen_sorted) < n_tickets:
        candidate = _find_best_valid_combination(
            sorted_balls=order,
            log_scores=log_scores,
            prefix_sums=prefix_sums,
            chosen_sets=chosen_sets,
            overlap_cap=current_cap,
            avoid_popular_patterns=avoid_popular_patterns,
        )
        if candidate is not None:
            chosen_sorted.append(candidate)
            chosen_sets.append(set(candidate))
        elif current_cap < 5:
            current_cap += 1
        else:
            break

    return _format_ticket_records(chosen_sorted, p)
