"""Tabular ML models (Logistic Regression and LightGBM) predicting per-number draw probabilities."""

from __future__ import annotations

from typing import Optional

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from toto_ml.config import MAIN_PICK_COUNT, NUM_BALLS
from toto_ml.models.base import BaseTotoModel, DrawHistory, build_feature_tensor, normalize_ball_probs


def _prepare_tabular_dataset(
    history: DrawHistory,
    end_idx: int,
    feature_tensor: Optional[np.ndarray],
    min_start: int = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """Build flattened (N_samples, F) and binary targets strictly from draws `min_start .. end_idx - 1`."""
    feats = feature_tensor if feature_tensor is not None else build_feature_tensor(history)
    start = min(min_start, max(1, end_idx // 4))
    if end_idx <= start:
        return np.empty((0, feats.shape[2]), dtype=np.float32), np.empty((0,), dtype=np.int32)
    x = feats[start:end_idx].reshape(-1, feats.shape[2])
    y = history.presence[start:end_idx].reshape(-1).astype(np.int32)
    return x, y


class LogisticRegressionModel(BaseTotoModel):
    model_id = "logistic_regression"
    display_name = "Tabular Logistic Regression"
    family = "Tabular ML"
    description = "L2-regularized linear classifier over 20 rolling frequency, gap, additional-number, and draw-context features."
    needs_periodic_retrain = True

    def __init__(self, c_reg: float = 0.2) -> None:
        self.c_reg = c_reg
        self._pipeline: Optional[Pipeline] = None

    def fit(
        self,
        history: DrawHistory,
        end_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> "LogisticRegressionModel":
        x, y = _prepare_tabular_dataset(history, end_idx, feature_tensor)
        if len(y) == 0 or len(np.unique(y)) < 2:
            self._pipeline = None
            return self
        import inspect

        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        clf_kwargs = {"max_iter": 250, "solver": "lbfgs"}
        if "alpha" in lr_params:
            clf_kwargs["alpha"] = 1.0 / self.c_reg
        else:
            clf_kwargs["C"] = self.c_reg
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(**clf_kwargs)),
            ]
        )
        pipe.fit(x, y)
        self._pipeline = pipe
        return self

    def predict_proba(
        self,
        history: DrawHistory,
        target_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self._pipeline is None:
            return np.full(NUM_BALLS, MAIN_PICK_COUNT / NUM_BALLS, dtype=np.float64)
        feats = feature_tensor if feature_tensor is not None else build_feature_tensor(history)
        x_t = feats[target_idx]  # (49, F)
        probs = self._pipeline.predict_proba(x_t)[:, 1]
        return normalize_ball_probs(probs)


class LightGBMModel(BaseTotoModel):
    model_id = "lightgbm"
    display_name = "Tabular LightGBM"
    family = "Tabular ML"
    description = "Regularized gradient-boosted decision trees over 20 leak-free rolling per-number and draw-context features."
    needs_periodic_retrain = True

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self._model: Optional[lgb.LGBMClassifier] = None

    def fit(
        self,
        history: DrawHistory,
        end_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> "LightGBMModel":
        x, y = _prepare_tabular_dataset(history, end_idx, feature_tensor)
        if len(y) == 0 or len(np.unique(y)) < 2:
            self._model = None
            return self
        clf = lgb.LGBMClassifier(
            n_estimators=75,
            learning_rate=0.04,
            num_leaves=15,
            max_depth=4,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_alpha=0.5,
            reg_lambda=2.0,
            random_state=self.random_state,
            n_jobs=2,
            verbosity=-1,
        )
        clf.fit(x, y)
        self._model = clf
        return self

    def predict_proba(
        self,
        history: DrawHistory,
        target_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self._model is None:
            return np.full(NUM_BALLS, MAIN_PICK_COUNT / NUM_BALLS, dtype=np.float64)
        feats = feature_tensor if feature_tensor is not None else build_feature_tensor(history)
        x_t = feats[target_idx]
        probs = self._model.predict_proba(x_t)[:, 1]
        return normalize_ball_probs(probs)
