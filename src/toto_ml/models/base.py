"""Shared draw history representation, leak-free feature engineering, and model base interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from toto_ml.config import MAIN_PICK_COUNT, NUM_BALLS


@dataclass(frozen=True)
class DrawHistory:
    """Chronologically ordered numpy view of modern 6/49 draws."""

    draw_numbers: np.ndarray  # (T,) int
    draw_dates: np.ndarray  # (T,) str
    wins: np.ndarray  # (T, 6) int in 1..49
    add_nums: np.ndarray  # (T,) int in 1..49
    presence: np.ndarray  # (T, 49) float32 in {0, 1}
    additional: np.ndarray  # (T, 49) float32 in {0, 1}

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame) -> "DrawHistory":
        df_sorted = df.sort_values("draw_number").reset_index(drop=True)
        n = len(df_sorted)
        wins = df_sorted[["win1", "win2", "win3", "win4", "win5", "win6"]].to_numpy(dtype=np.int32)
        add_nums = df_sorted["additional_number"].to_numpy(dtype=np.int32)

        presence = np.zeros((n, NUM_BALLS), dtype=np.float32)
        rows = np.repeat(np.arange(n), MAIN_PICK_COUNT)
        presence[rows, wins.ravel() - 1] = 1.0

        additional = np.zeros((n, NUM_BALLS), dtype=np.float32)
        if n > 0:
            additional[np.arange(n), add_nums - 1] = 1.0

        return cls(
            draw_numbers=df_sorted["draw_number"].to_numpy(dtype=np.int32),
            draw_dates=df_sorted["draw_date"].astype(str).to_numpy(),
            wins=wins,
            add_nums=add_nums,
            presence=presence,
            additional=additional,
        )

    def __len__(self) -> int:
        return len(self.draw_numbers)


def normalize_ball_probs(raw_scores: np.ndarray, target_sum: float = float(MAIN_PICK_COUNT)) -> np.ndarray:
    """Normalize 49 non-negative scores into valid marginal probabilities summing to target_sum (6.0)."""
    p = np.asarray(raw_scores, dtype=np.float64).copy()
    p = np.nan_to_num(p, nan=target_sum / NUM_BALLS, posinf=0.95, neginf=1e-4)
    p = np.maximum(p, 1e-6)
    total = float(p.sum())
    if total <= 0:
        return np.full(NUM_BALLS, target_sum / NUM_BALLS, dtype=np.float64)

    p = p * (target_sum / total)
    # Iteratively project into [1e-4, 0.99] while preserving sum = target_sum
    for _ in range(12):
        clipped = np.clip(p, 1e-4, 0.99)
        diff = target_sum - float(clipped.sum())
        if abs(diff) < 1e-9:
            p = clipped
            break
        free = (clipped > 1e-4 + 1e-9) & (clipped < 0.99 - 1e-9)
        if not np.any(free):
            p = clipped
            break
        clipped[free] += diff * (clipped[free] / clipped[free].sum())
        p = clipped
    return np.clip(p, 1e-4, 0.99)


FEATURE_NAMES = [
    "rate_10",
    "rate_25",
    "rate_50",
    "rate_100",
    "rate_all",
    "ewma_fast",
    "ewma_slow",
    "gap_norm",
    "gap_log",
    "add_rate_50",
    "was_add_prev",
    "was_main_prev",
    "ball_norm",
    "is_odd",
    "is_high",
    "decade_norm",
    "is_birthday",
    "prev5_mean_sum_norm",
    "prev_odd_ratio",
    "prev_high_ratio",
]


def build_feature_tensor(history: DrawHistory) -> np.ndarray:
    """Build leak-free feature tensor of shape (T + 1, 49, F).

    Row `t` (for t = 1..T) uses strictly draws `0..t-1`:
      - Rows `t = 1..T-1` are training/eval features for predicting draw `t`.
      - Row `t = T` is the feature vector for predicting the upcoming next draw!
    Row `0` is filled with neutral prior values.
    """
    t_len = len(history)
    n_feat = len(FEATURE_NAMES)
    feats = np.zeros((t_len + 1, NUM_BALLS, n_feat), dtype=np.float32)

    p_prior = MAIN_PICK_COUNT / NUM_BALLS
    exp_gap = NUM_BALLS / MAIN_PICK_COUNT

    # Static ball features
    balls = np.arange(1, NUM_BALLS + 1, dtype=np.float32)
    ball_norm = balls / float(NUM_BALLS)
    is_odd = (balls % 2 == 1).astype(np.float32)
    is_high = (balls >= 25).astype(np.float32)
    decade_norm = ((balls - 1) // 10) / 4.0
    is_birthday = (balls <= 31).astype(np.float32)

    # Precompute cumulative sums for O(1) window means
    pres = history.presence  # (T, 49)
    add = history.additional  # (T, 49)
    csum_pres = np.vstack([np.zeros((1, NUM_BALLS), dtype=np.float32), np.cumsum(pres, axis=0)])
    csum_add = np.vstack([np.zeros((1, NUM_BALLS), dtype=np.float32), np.cumsum(add, axis=0)])

    draw_sums = history.wins.sum(axis=1).astype(np.float32)  # (T,)
    csum_sums = np.concatenate([[0.0], np.cumsum(draw_sums)])
    odd_ratios = (history.wins % 2 == 1).mean(axis=1).astype(np.float32)
    high_ratios = (history.wins >= 25).mean(axis=1).astype(np.float32)

    # Incremental EWMA and gap tracking
    ewma_fast = np.full(NUM_BALLS, p_prior, dtype=np.float32)
    ewma_slow = np.full(NUM_BALLS, p_prior, dtype=np.float32)
    alpha_fast = 1.0 - 0.5 ** (1.0 / 10.0)
    alpha_slow = 1.0 - 0.5 ** (1.0 / 30.0)
    gap = np.full(NUM_BALLS, exp_gap, dtype=np.float32)

    # Neutral prior at t = 0
    feats[0, :, 0:7] = p_prior
    feats[0, :, 7] = 1.0
    feats[0, :, 8] = np.log1p(exp_gap)
    feats[0, :, 9] = 1.0 / NUM_BALLS
    feats[0, :, 12] = ball_norm
    feats[0, :, 13] = is_odd
    feats[0, :, 14] = is_high
    feats[0, :, 15] = decade_norm
    feats[0, :, 16] = is_birthday
    feats[0, :, 17] = 0.0
    feats[0, :, 18] = 0.5
    feats[0, :, 19] = 0.5

    for t in range(1, t_len + 1):
        prev_pres = pres[t - 1]
        prev_add = add[t - 1]

        ewma_fast = (1.0 - alpha_fast) * ewma_fast + alpha_fast * prev_pres
        ewma_slow = (1.0 - alpha_slow) * ewma_slow + alpha_slow * prev_pres
        gap = np.where(prev_pres > 0.5, 1.0, gap + 1.0)

        for idx_w, w in enumerate((10, 25, 50, 100)):
            start = max(0, t - w)
            denom = float(t - start)
            feats[t, :, idx_w] = (csum_pres[t] - csum_pres[start]) / denom

        feats[t, :, 4] = csum_pres[t] / float(t)
        feats[t, :, 5] = ewma_fast
        feats[t, :, 6] = ewma_slow
        feats[t, :, 7] = gap / exp_gap
        feats[t, :, 8] = np.log1p(gap)

        add_start = max(0, t - 50)
        feats[t, :, 9] = (csum_add[t] - csum_add[add_start]) / float(t - add_start)
        feats[t, :, 10] = prev_add
        feats[t, :, 11] = prev_pres

        feats[t, :, 12] = ball_norm
        feats[t, :, 13] = is_odd
        feats[t, :, 14] = is_high
        feats[t, :, 15] = decade_norm
        feats[t, :, 16] = is_birthday

        s_start = max(0, t - 5)
        mean_sum_5 = (csum_sums[t] - csum_sums[s_start]) / float(t - s_start)
        feats[t, :, 17] = (mean_sum_5 - 150.0) / 33.0
        feats[t, :, 18] = odd_ratios[t - 1]
        feats[t, :, 19] = high_ratios[t - 1]

    return feats


class BaseTotoModel(ABC):
    """Common interface for all benchmarked TOTO models."""

    model_id: str
    display_name: str
    family: str
    description: str
    needs_periodic_retrain: bool = False

    @abstractmethod
    def fit(
        self,
        history: DrawHistory,
        end_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> "BaseTotoModel":
        """Fit model using strictly draws `0 .. end_idx - 1`."""

    @abstractmethod
    def predict_proba(
        self,
        history: DrawHistory,
        target_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Predict 49 marginal probabilities (summing to 6.0) for draw `target_idx`,
        using only information strictly prior to `target_idx`."""
