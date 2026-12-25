"""Exact Singapore Pools TOTO 6/49 Group 1-7 prize matching and dilution-aware payouts."""

from __future__ import annotations

from typing import Optional

from toto_ml.config import FALLBACK_VARIABLE_PRIZES_SGD, FIXED_PRIZES_SGD
from toto_ml.data.storage import PrizeTierRecord


def match_prize_group(
    ticket_numbers: set[int] | list[int] | tuple[int, ...],
    winning_numbers: set[int] | list[int] | tuple[int, ...],
    additional_number: int,
) -> tuple[int, bool, Optional[int]]:
    """Return (main_matches, matched_additional, prize_group_or_None)."""
    t_set = set(ticket_numbers)
    w_set = set(winning_numbers)
    main_matches = len(t_set & w_set)
    has_add = additional_number in t_set

    if main_matches == 6:
        return main_matches, has_add, 1
    if main_matches == 5 and has_add:
        return main_matches, has_add, 2
    if main_matches == 5:
        return main_matches, has_add, 3
    if main_matches == 4 and has_add:
        return main_matches, has_add, 4
    if main_matches == 4:
        return main_matches, has_add, 5
    if main_matches == 3 and has_add:
        return main_matches, has_add, 6
    if main_matches == 3:
        return main_matches, has_add, 7
    return main_matches, has_add, None


def calculate_ticket_payout(
    prize_group: Optional[int],
    draw_prizes: Optional[dict[int, PrizeTierRecord]] = None,
    group1_pool: Optional[float] = None,
) -> float:
    """Compute realistic SGD payout for a winning Ordinary entry using share dilution on Groups 1-4.

    - Groups 5, 6, 7: official fixed payouts ($50, $25, $10).
    - Groups 1-4 (pari-mutuel):
        * If actual historical winning shares > 0 and share_amount is known:
          diluted payout = (share_amount * winning_shares) / (winning_shares + 1).
        * If Group 1 had 0 winners (snowballed) and group1_pool is known:
          you would have been the sole winner -> full group1_pool.
        * Otherwise: official realistic median fallback payout.
    """
    if prize_group is None:
        return 0.0
    if prize_group in FIXED_PRIZES_SGD:
        return FIXED_PRIZES_SGD[prize_group]

    if draw_prizes and prize_group in draw_prizes:
        tier = draw_prizes[prize_group]
        if tier.winning_shares > 0 and tier.share_amount is not None and tier.share_amount > 0:
            total_pool = tier.share_amount * tier.winning_shares
            return float(total_pool / (tier.winning_shares + 1))
        if prize_group == 1 and tier.winning_shares == 0 and group1_pool is not None and group1_pool > 0:
            return float(group1_pool)

    if prize_group == 1 and group1_pool is not None and group1_pool > 0:
        return float(group1_pool)

    return float(FALLBACK_VARIABLE_PRIZES_SGD.get(prize_group, 0.0))
