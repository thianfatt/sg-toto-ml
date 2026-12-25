"""Model registry and ensemble / anti-popularity probability blender."""

from __future__ import annotations

from typing import Callable

import numpy as np

from toto_ml.models.base import BaseTotoModel, normalize_ball_probs
from toto_ml.models.heuristics import (
    AntiPopularityModel,
    EWMAFrequencyModel,
    MarkovCooccurrenceModel,
    OverdueGapModel,
    UniformRandomModel,
    compute_anti_popularity_weights,
)
from toto_ml.models.tabular import LightGBMModel, LogisticRegressionModel
from toto_ml.models.transformer import CausalTransformerModel

MODEL_FACTORIES: dict[str, Callable[[], BaseTotoModel]] = {
    "uniform_random": UniformRandomModel,
    "ewma_hot": EWMAFrequencyModel,
    "overdue_gap": OverdueGapModel,
    "markov_cooc": MarkovCooccurrenceModel,
    "logistic_regression": LogisticRegressionModel,
    "lightgbm": LightGBMModel,
    "causal_transformer": CausalTransformerModel,
    "anti_popularity": AntiPopularityModel,
}

MODEL_SPECS: dict[str, dict] = {
    mid: {
        "id": mid,
        "display_name": factory().display_name,
        "family": factory().family,
        "description": factory().description,
        "needs_periodic_retrain": factory().needs_periodic_retrain,
    }
    for mid, factory in MODEL_FACTORIES.items()
}


def create_model(model_id: str) -> BaseTotoModel:
    if model_id not in MODEL_FACTORIES:
        raise ValueError(f"Unknown model_id '{model_id}'. Valid options: {sorted(MODEL_FACTORIES)}")
    return MODEL_FACTORIES[model_id]()


def list_model_specs() -> list[dict]:
    return [MODEL_SPECS[k] for k in MODEL_FACTORIES]


def blend_probabilities(
    model_probs: dict[str, np.ndarray],
    weights: dict[str, float],
    anti_popularity_strength: float = 0.0,
) -> np.ndarray:
    """Blend probability vectors from one or more models and optionally apply Anti-Popularity overlay."""
    active = [(mid, float(w)) for mid, w in weights.items() if float(w) > 0 and mid in model_probs]
    if not active:
        raise ValueError("At least one valid model with positive weight is required.")

    total_w = sum(w for _, w in active)
    blended = np.zeros(49, dtype=np.float64)
    for mid, w in active:
        blended += (w / total_w) * np.asarray(model_probs[mid], dtype=np.float64)

    if anti_popularity_strength > 0.0:
        strength = float(np.clip(anti_popularity_strength, 0.0, 1.0))
        ap_weights = compute_anti_popularity_weights()
        # Smooth power scaling: strength=0 -> multiplier 1.0, strength=1 -> full anti-popularity factor
        multiplier = ap_weights ** strength
        blended = blended * multiplier

    return normalize_ball_probs(blended)
