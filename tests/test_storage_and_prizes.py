"""Tests for SQLite storage, CSV round-trip, HTML parsing, and SG Pools Group 1-7 prize math."""

from __future__ import annotations

import pytest

from toto_ml.backtest.prizes import calculate_ticket_payout, match_prize_group
from toto_ml.config import FALLBACK_VARIABLE_PRIZES_SGD, FIXED_PRIZES_SGD
from toto_ml.data.storage import DrawRecord, PrizeTierRecord, TotoDatabase
from toto_ml.data.sync import parse_sg_pools_draw_html


SAMPLE_SG_HTML = """
<html><body>
  <th width='50%' class='drawDate'>Mon, 21 Dec 2026</th>
  <th width='50%' class='drawNumber'>Draw No. 4245</th>
  <td class='win1'>1</td><td class='win2'>3</td><td class='win3'>38</td>
  <td class='win4'>40</td><td class='win5'>44</td><td class='win6'>46</td>
  <td class='additional'>34</td>
  <td class='jackpotPrize'>$1,291,143</td>
  <table class='table table-striped tableWinningShares'>
    <tbody>
      <tr><th>Prize Group</th><th>Share Amount</th><th>No. of Winning Shares</th></tr>
      <tr><td>Group 1</td><td>-</td><td>-</td></tr>
      <tr><td>Group 2</td><td>$271,820</td><td>1</td></tr>
      <tr><td>Group 3</td><td>$2,427</td><td>77</td></tr>
      <tr><td>Group 4</td><td>$488</td><td>209</td></tr>
      <tr><td>Group 5</td><td>$50</td><td>4,714</td></tr>
      <tr><td>Group 6</td><td>$25</td><td>6,222</td></tr>
      <tr><td>Group 7</td><td>$10</td><td>90,390</td></tr>
    </tbody>
  </table>
</body></html>
"""


def test_parse_sg_pools_html():
    rec = parse_sg_pools_draw_html(SAMPLE_SG_HTML)
    assert rec is not None
    assert rec.draw_number == 4245
    assert rec.draw_date == "2026-12-21"
    assert rec.winning_numbers == (1, 3, 38, 40, 44, 46)
    assert rec.additional_number == 34
    assert rec.group1_pool == 1_291_143.0
    assert len(rec.prizes) == 7
    assert rec.prizes[0] == PrizeTierRecord(prize_group=1, share_amount=None, winning_shares=0)
    assert rec.prizes[1] == PrizeTierRecord(prize_group=2, share_amount=271_820.0, winning_shares=1)


def test_storage_filters_pre_2014_and_roundtrips_csv(tmp_path):
    db = TotoDatabase(tmp_path / "test.db")
    old_rec = DrawRecord(
        draw_number=2990,
        draw_date="2014-09-25",
        winning_numbers=(1, 2, 3, 4, 5, 6),
        additional_number=7,
        source="archive",
    )
    new_rec = parse_sg_pools_draw_html(SAMPLE_SG_HTML)
    assert new_rec is not None

    n_draws, n_prizes = db.upsert_draws([old_rec, new_rec], modern_era_only=True)
    assert n_draws == 1
    assert n_prizes == 7

    df = db.load_draws_df()
    assert len(df) == 1
    assert int(df.iloc[0]["draw_number"]) == 4245

    csv_text = db.export_csv()
    db2 = TotoDatabase(tmp_path / "reimport.db")
    d2, p2 = db2.import_csv_text(csv_text)
    assert d2 == 1
    assert p2 == 4  # exported G1..G4 share rows
    assert db2.get_summary()["total_draws"] == 1


def test_prize_matching_all_groups():
    wins = {1, 3, 38, 40, 44, 46}
    add = 34
    assert match_prize_group([1, 3, 38, 40, 44, 46], wins, add) == (6, False, 1)
    assert match_prize_group([1, 3, 38, 40, 44, 34], wins, add) == (5, True, 2)
    assert match_prize_group([1, 3, 38, 40, 44, 49], wins, add) == (5, False, 3)
    assert match_prize_group([1, 3, 38, 40, 34, 49], wins, add) == (4, True, 4)
    assert match_prize_group([1, 3, 38, 40, 12, 49], wins, add) == (4, False, 5)
    assert match_prize_group([1, 3, 38, 34, 12, 49], wins, add) == (3, True, 6)
    assert match_prize_group([1, 3, 38, 10, 12, 49], wins, add) == (3, False, 7)
    assert match_prize_group([1, 3, 34, 10, 12, 49], wins, add) == (2, True, None)


def test_dilution_aware_payout_calculation():
    draw_prizes = {
        1: PrizeTierRecord(prize_group=1, share_amount=None, winning_shares=0),
        2: PrizeTierRecord(prize_group=2, share_amount=200_000.0, winning_shares=1),
        3: PrizeTierRecord(prize_group=3, share_amount=2_000.0, winning_shares=9),
    }
    # Sole winner on snowballed Group 1 wins full pool
    assert calculate_ticket_payout(1, draw_prizes=draw_prizes, group1_pool=1_500_000.0) == 1_500_000.0
    # Diluted Group 2: 200k * 1 / (1 + 1) = 100k
    assert calculate_ticket_payout(2, draw_prizes=draw_prizes) == pytest.approx(100_000.0)
    # Diluted Group 3: 2k * 9 / 10 = 1800
    assert calculate_ticket_payout(3, draw_prizes=draw_prizes) == pytest.approx(1_800.0)
    # Fixed payouts
    assert calculate_ticket_payout(5, draw_prizes=draw_prizes) == FIXED_PRIZES_SGD[5]
    assert calculate_ticket_payout(6, draw_prizes=draw_prizes) == FIXED_PRIZES_SGD[6]
    assert calculate_ticket_payout(7, draw_prizes=draw_prizes) == FIXED_PRIZES_SGD[7]
    # Fallback when share data missing
    assert calculate_ticket_payout(4, draw_prizes=None) == FALLBACK_VARIABLE_PRIZES_SGD[4]
    assert calculate_ticket_payout(None, draw_prizes=draw_prizes) == 0.0
