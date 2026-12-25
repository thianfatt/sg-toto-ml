"""Baseline, recency/gap heuristics, Markov co-occurrence, and anti-popularity models."""

from __future__ import annotations

from typing import Optional

import numpy as np

from toto_ml.config import MAIN_PICK_COUNT, NUM_BALLS
from toto_ml.models.base import BaseTotoModel, DrawHistory, normalize_ball_probs


def compute_anti_popularity_weights() -> np.ndarray:
    """Return relative unpopularity weights for numbers 1..49.

    Empirical lottery studies consistently show human players over-select:
      - Calendar/birthday numbers 1..31 (especially 1..12)
      - Culturally popular numbers in Singapore (7, 8, 9, 18, 28, 38, 48)
    Higher weight = less popular among human players -> lower jackpot-sharing risk if drawn.
    """
    weights = np.ones(NUM_BALLS, dtype=np.float64)
    for b in range(1, NUM_BALLS + 1):
        idx = b - 1
        if b <= 12:
            weights[idx] = 0.65  # Both day & month
        elif b <= 31:
            weights[idx] = 0.80  # Calendar day
        else:
            weights[idx] = 1.42  # Above 31 (non-birthday)

        # Mild additional penalty on culturally popular lucky endings / single digits
        if b in (7, 8, 9, 18, 28):
            weights[idx] *= 0.88
        elif b in (38, 48):
            weights[idx] *= 0.93
        # Slight boost for awkward/unpopular numbers (e.g. 34, 37, 41, 43, 44, 46, 47)
        if b in (34, 37, 41, 43, 44, 46, 47):
            weights[idx] *= 1.06
    return weights


class UniformRandomModel(BaseTotoModel):
    model_id = "uniform_random"
    display_name = "Uniform Random Baseline"
    family = "Baseline"
    description = "True theoretical prior: every ball 1–49 has equal probability 6/49 (12.24%)."
    needs_periodic_retrain = False

    def fit(self, history: DrawHistory, end_idx: int, feature_tensor: Optional[np.ndarray] = None) -> "UniformRandomModel":
        return self

    def predict_proba(self, history: DrawHistory, target_idx: int, feature_tensor: Optional[np.ndarray] = None) -> np.ndarray:
        return np.full(NUM_BALLS, MAIN_PICK_COUNT / NUM_BALLS, dtype=np.float64)


class EWMAFrequencyModel(BaseTotoModel):
    model_id = "ewma_hot"
    display_name = "EWMA Hot / Recency"
    family = "Heuristic"
    description = "Exponentially weighted moving average favoring recently frequent balls, shrunk toward uniform."
    needs_periodic_retrain = False

    def __init__(self, half_life: float = 25.0, shrinkage: float = 0.45) -> None:
        self.half_life = half_life
        self.shrinkage = shrinkage

    def fit(self, history: DrawHistory, end_idx: int, feature_tensor: Optional[np.ndarray] = None) -> "EWMAFrequencyModel":
        return self

    def predict_proba(self, history: DrawHistory, target_idx: int, feature_tensor: Optional[np.ndarray] = None) -> np.ndarray:
        if target_idx <= 0:
            return np.full(NUM_BALLS, MAIN_PICK_COUNT / NUM_BALLS, dtype=np.float64)
        # Compute EWMA over draws 0..target_idx-1 (fast slice of last 250 draws captures >99.9% weight)
        start = max(0, target_idx - 250)
        window = history.presence[start:target_idx]  # (W, 49)
        ages = np.arange(len(window) - 1, -1, -1, dtype=np.float64)
        decay = 0.5 ** (ages / self.half_life)
        decay /= decay.sum()
        ewma = decay @ window  # (49,)
        prior = MAIN_PICK_COUNT / NUM_BALLS
        blended = (1.0 - self.shrinkage) * ewma + self.shrinkage * prior
        return normalize_ball_probs(blended)


class OverdueGapModel(BaseTotoModel):
    model_id = "overdue_gap"
    display_name = "Overdue / Gap-Since-Seen"
    family = "Heuristic"
    description = "Tests the gambler's-fallacy hypothesis by up-weighting balls with the longest current absence."
    needs_periodic_retrain = False

    def __init__(self, strength: float = 0.35) -> None:
        self.strength = strength

    def fit(self, history: DrawHistory, end_idx: int, feature_tensor: Optional[np.ndarray] = None) -> "OverdueGapModel":
        return self

    def predict_proba(self, history: DrawHistory, target_idx: int, feature_tensor: Optional[np.ndarray] = None) -> np.ndarray:
        if target_idx <= 0:
            return np.full(NUM_BALLS, MAIN_PICK_COUNT / NUM_BALLS, dtype=np.float64)
        if feature_tensor is not None:
            gap_norm = feature_tensor[target_idx, :, 7].astype(np.float64)
        else:
            pres = history.presence[:target_idx]
            gaps = np.empty(NUM_BALLS, dtype=np.float64)
            for b in range(NUM_BALLS):
                idx = np.flatnonzero(pres[:, b])
                gaps[b] = float(target_idx - idx[-1]) if len(idx) else float(target_idx + 1)
            gap_norm = gaps / (NUM_BALLS / MAIN_PICK_COUNT)
        # Smooth sub-linear score so extreme outliers don't collapse probabilities
        scores = 1.0 + self.strength * np.tanh(gap_norm - 1.0)
        return normalize_ball_probs(scores)


class MarkovCooccurrenceModel(BaseTotoModel):
    model_id = "markov_cooc"
    display_name = "Markov & Pair Co-Occurrence"
    family = "Graph / Markov"
    description = "Combines smoothed draw-to-draw transition probabilities and historical pair affinity from the prior draw."
    needs_periodic_retrain = False

    def __init__(self, smoothing: float = 25.0, transition_weight: float = 0.65) -> None:
        self.smoothing = smoothing
        self.transition_weight = transition_weight

    def fit(self, history: DrawHistory, end_idx: int, feature_tensor: Optional[np.ndarray] = None) -> "MarkovCooccurrenceModel":
        return self

    def predict_proba(self, history: DrawHistory, target_idx: int, feature_tensor: Optional[np.ndarray] = None) -> np.ndarray:
        if target_idx < 5:
            return np.full(NUM_BALLS, MAIN_PICK_COUNT / NUM_BALLS, dtype=np.float64)

        pres = history.presence[:target_idx].astype(np.float64)
        prev_balls = np.flatnonzero(pres[-1] > 0.5)
        prior = MAIN_PICK_COUNT / NUM_BALLS

        # 1. Transition matrix: P(j at t | i at t-1)
        x_prev = pres[:-1]
        x_next = pres[1:]
        trans_counts = x_prev.T @ x_next  # (49, 49)
        prev_totals = x_prev.sum(axis=0)  # (49,)

        trans_scores = np.zeros(NUM_BALLS, dtype=np.float64)
        for i in prev_balls:
            trans_scores += (trans_counts[i] + self.smoothing * prior) / (prev_totals[i] + self.smoothing)
        trans_scores /= max(1, len(prev_balls))

        # 2. Same-draw co-occurrence affinity with previous draw's numbers
        cooc_counts = pres.T @ pres  # (49, 49)
        np.fill_diagonal(cooc_counts, 0.0)
        ball_totals = pres.sum(axis=0)
        p_pair_cond = (MAIN_PICK_COUNT - 1) / (NUM_BALLS - 1)

        cooc_scores = np.zeros(NUM_BALLS, dtype=np.float64)
        for i in prev_balls:
            cooc_scores += (cooc_counts[i] + self.smoothing * p_pair_cond) / (ball_totals[i] + self.smoothing)
        cooc_scores /= max(1, len(prev_balls))

        blended = self.transition_weight * trans_scores + (1.0 - self.transition_weight) * cooc_scores
        return normalize_ball_probs(blended)


class AntiPopularityModel(BaseTotoModel):
    model_id = "anti_popularity"
    display_name = "Anti-Popularity (Payout-Split)"
    family = "Game Theory / EV"
    description = "Up-weights numbers >31 and unpopular digits to reduce jackpot-splitting risk if you win."
    needs_periodic_retrain = False

    def __init__(self) -> None:
        self._probs = normalize_ball_probs(compute_anti_popularity_weights())

    def fit(self, history: DrawHistory, end_idx: int, feature_tensor: Optional[np.ndarray] = None) -> "AntiPopularityModel":
        return self

    def predict_proba(self, history: DrawHistory, target_idx: int, feature_tensor: Optional[np.ndarray] = None) -> np.ndarray:
        return self._probs.copy()
