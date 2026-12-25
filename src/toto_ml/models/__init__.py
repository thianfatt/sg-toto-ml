"""Benchmark models, feature engineering, and ensemble blending for TOTO 6/49."""

from .base import DrawHistory, BaseTotoModel, build_feature_tensor, normalize_ball_probs
from .heuristics import (
    UniformRandomModel,
    EWMAFrequencyModel,
    OverdueGapModel,
    MarkovCooccurrenceModel,
    AntiPopularityModel,
    compute_anti_popularity_weights,
)
from .tabular import LogisticRegressionModel, LightGBMModel
from .transformer import CausalTransformerModel
from .registry import MODEL_SPECS, create_model, list_model_specs, blend_probabilities

__all__ = [
    "DrawHistory",
    "BaseTotoModel",
    "build_feature_tensor",
    "normalize_ball_probs",
    "UniformRandomModel",
    "EWMAFrequencyModel",
    "OverdueGapModel",
    "MarkovCooccurrenceModel",
    "AntiPopularityModel",
    "compute_anti_popularity_weights",
    "LogisticRegressionModel",
    "LightGBMModel",
    "CausalTransformerModel",
    "MODEL_SPECS",
    "create_model",
    "list_model_specs",
    "blend_probabilities",
]
