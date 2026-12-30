"""Tests for leak-free features, all 8 models, ensemble blending, and diversified sampler."""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from toto_ml.models.base import DrawHistory, build_feature_tensor
from toto_ml.models.registry import MODEL_FACTORIES, blend_probabilities, create_model
from toto_ml.sampling.generator import generate_deterministic_top_tickets, sample_diversified_tickets


def _synthetic_history(n: int = 90, seed: int = 11) -> DrawHistory:
    rng = np.random.default_rng(seed)
    start = date(2020, 1, 2)
    rows = []
    for i in range(n):
        pick = rng.choice(np.arange(1, 50), size=7, replace=False)
        wins = sorted(int(x) for x in pick[:6])
        rows.append(
            {
                "draw_number": 3500 + i,
                "draw_date": (start + timedelta(days=3 * i)).isoformat(),
                "win1": wins[0],
                "win2": wins[1],
                "win3": wins[2],
                "win4": wins[3],
                "win5": wins[4],
                "win6": wins[5],
                "additional_number": int(pick[6]),
            }
        )
    return DrawHistory.from_dataframe(pd.DataFrame(rows))


def test_feature_tensor_is_strictly_leak_free():
    hist1 = _synthetic_history(n=60, seed=5)
    feats1 = build_feature_tensor(hist1)

    # Mutate draw index 50 and verify features predicting draw 50 (feats[50]) are completely unchanged
    pres2 = hist1.presence.copy()
    pres2[50] = 0.0
    pres2[50, :6] = 1.0
    wins2 = hist1.wins.copy()
    wins2[50] = np.array([1, 2, 3, 4, 5, 6], dtype=np.int32)
    hist2 = DrawHistory(
        draw_numbers=hist1.draw_numbers,
        draw_dates=hist1.draw_dates,
        wins=wins2,
        add_nums=hist1.add_nums,
        presence=pres2,
        additional=hist1.additional,
    )
    feats2 = build_feature_tensor(hist2)

    np.testing.assert_allclose(feats1[50], feats2[50])
    # Draw 51 features SHOULD reflect the change at draw 50
    assert not np.allclose(feats1[51], feats2[51])


@pytest.mark.parametrize("model_id", list(MODEL_FACTORIES.keys()))
def test_all_models_produce_calibrated_probs(model_id: str):
    hist = _synthetic_history(n=70, seed=42)
    feats = build_feature_tensor(hist)
    model = create_model(model_id)
    if model_id == "causal_transformer":
        model.epochs = 2  # keep unit test snappy
    model.fit(hist, end_idx=65, feature_tensor=feats)
    probs = model.predict_proba(hist, target_idx=65, feature_tensor=feats)

    assert probs.shape == (49,)
    assert np.all(probs > 0.0) and np.all(probs < 1.0)
    assert probs.sum() == pytest.approx(6.0, abs=1e-4)


def test_ensemble_blend_and_anti_popularity_overlay():
    uniform = np.full(49, 6.0 / 49.0)
    blended = blend_probabilities(
        {"uniform_random": uniform},
        {"uniform_random": 1.0},
        anti_popularity_strength=1.0,
    )
    assert blended.sum() == pytest.approx(6.0, abs=1e-4)
    # Mean probability for non-birthday numbers (32..49) should exceed birthday numbers (1..31)
    assert blended[31:].mean() > blended[:31].mean()


def test_diversified_ticket_sampler_respects_constraints():
    probs = np.full(49, 6.0 / 49.0)
    tickets = sample_diversified_tickets(
        probs,
        n_tickets=6,
        temperature=1.0,
        max_overlap=1,
        seed=2026,
    )
    assert len(tickets) == 6
    sets = []
    for tk in tickets:
        nums = tk["numbers"]
        assert len(nums) == 6
        assert nums == sorted(set(nums))
        assert all(1 <= n <= 49 for n in nums)
        sets.append(set(nums))

    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert len(sets[i] & sets[j]) <= 1

    # Deterministic with same seed
    tickets_repeat = sample_diversified_tickets(
        probs, n_tickets=6, temperature=1.0, max_overlap=1, seed=2026
    )
    assert [t["numbers"] for t in tickets] == [t["numbers"] for t in tickets_repeat]


def test_deterministic_top_tickets_exact_ranking_and_overlap():
    # Give balls 49, 48, 47, ... strictly decreasing probabilities (ball 49 highest)
    probs = np.linspace(0.05, 0.20, 49)
    probs = probs * (6.0 / probs.sum())

    # Ticket #1 must be exact top-6: [44, 45, 46, 47, 48, 49]
    # Ticket #2 with max_overlap=2 must share top-2 (48, 49) + next 4 highest (40, 41, 42, 43)
    tickets = generate_deterministic_top_tickets(probs, n_tickets=3, max_overlap=2)
    assert len(tickets) == 3
    assert tickets[0]["numbers"] == [44, 45, 46, 47, 48, 49]
    assert tickets[1]["numbers"] == [40, 41, 42, 43, 48, 49]
    assert len(set(tickets[0]["numbers"]) & set(tickets[1]["numbers"])) == 2
    assert len(set(tickets[0]["numbers"]) & set(tickets[2]["numbers"])) <= 2
    assert len(set(tickets[1]["numbers"]) & set(tickets[2]["numbers"])) <= 2

    # Disjoint mode (max_overlap=0) should pick consecutive 6-ball blocks from top
    disjoint = generate_deterministic_top_tickets(probs, n_tickets=2, max_overlap=0)
    assert disjoint[0]["numbers"] == [44, 45, 46, 47, 48, 49]
    assert disjoint[1]["numbers"] == [38, 39, 40, 41, 42, 43]

    # Never reject arithmetic sequences or all-birthday (<=31) combinations
    low_probs = np.linspace(0.20, 0.05, 49)
    low_probs = low_probs * (6.0 / low_probs.sum())
    low_det = generate_deterministic_top_tickets(low_probs, n_tickets=1, max_overlap=2)
    assert low_det[0]["numbers"] == [1, 2, 3, 4, 5, 6]

    # Exact repeatability across calls (no RNG)
    repeat = generate_deterministic_top_tickets(probs, n_tickets=3, max_overlap=2)
    assert [t["numbers"] for t in tickets] == [t["numbers"] for t in repeat]
