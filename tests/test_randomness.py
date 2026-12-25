"""Tests for statistical randomness diagnostics on uniform and biased synthetic draws."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from toto_ml.analysis.randomness import run_randomness_audit


def _make_draws_df(n: int = 400, biased: bool = False, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = date(2016, 1, 4)
    rows = []
    weights = np.ones(49, dtype=float)
    if biased:
        weights[:10] = 4.5  # strong artificial bias toward balls 1..10
    weights /= weights.sum()

    for i in range(n):
        pick = rng.choice(np.arange(1, 50), size=7, replace=False, p=weights)
        wins = sorted(int(x) for x in pick[:6])
        add = int(pick[6])
        d = start + timedelta(days=3 * i)
        rows.append(
            {
                "draw_number": 3000 + i,
                "draw_date": d.isoformat(),
                "win1": wins[0],
                "win2": wins[1],
                "win3": wins[2],
                "win4": wins[3],
                "win5": wins[4],
                "win6": wins[5],
                "additional_number": add,
                "group1_pool": 1_000_000.0,
                "source": "synthetic",
            }
        )
    return pd.DataFrame(rows)


def test_randomness_audit_passes_on_uniform_draws():
    df = _make_draws_df(n=500, biased=False, seed=123)
    report = run_randomness_audit(df)
    assert report["n_draws"] == 500
    assert report["total_tests"] == 9
    assert report["passed_tests"] >= 7
    assert report["pair_analysis"]["fdr_significant_count"] == 0
    assert len(report["ball_stats"]) == 49
    assert len(report["pair_analysis"]["lift_matrix"]) == 49


def test_randomness_audit_flags_biased_draws():
    df = _make_draws_df(n=400, biased=True, seed=99)
    report = run_randomness_audit(df)
    by_id = {t["id"]: t for t in report["tests"]}
    assert by_id["main_uniformity"]["passed"] is False
    assert by_id["main_uniformity"]["p_value"] < 0.001
    assert by_id["ks_draw_sum"]["passed"] is False
