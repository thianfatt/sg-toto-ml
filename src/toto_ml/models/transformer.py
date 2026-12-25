"""PyTorch Causal Transformer Encoder over historical TOTO draw sequences."""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from toto_ml.config import MAIN_PICK_COUNT, NUM_BALLS
from toto_ml.models.base import BaseTotoModel, DrawHistory, normalize_ball_probs


def _build_draw_tokens(history: DrawHistory, end_idx: int) -> np.ndarray:
    """Construct per-draw token vectors of shape (end_idx, 101):
      - 49 multi-hot main numbers
      - 49 one-hot additional number
      - 3 normalized draw summary scalars (sum, odd ratio, high ratio)
    """
    pres = history.presence[:end_idx]  # (T, 49)
    add = history.additional[:end_idx]  # (T, 49)
    wins = history.wins[:end_idx]
    sums = ((wins.sum(axis=1, keepdims=True) - 150.0) / 33.0).astype(np.float32)
    odd_r = (wins % 2 == 1).mean(axis=1, keepdims=True).astype(np.float32)
    high_r = (wins >= 25).mean(axis=1, keepdims=True).astype(np.float32)
    return np.concatenate([pres, add, sums, odd_r, high_r], axis=1).astype(np.float32)


class _TotoCausalTransformerNet(nn.Module):
    def __init__(
        self,
        input_dim: int = 101,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 2,
        seq_len: int = 32,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, NUM_BALLS)

        # Initialize head bias to the exact marginal log-odds log(6 / 43) for stable calibration
        prior_logit = float(np.log(MAIN_PICK_COUNT / (NUM_BALLS - MAIN_PICK_COUNT)))
        nn.init.constant_(self.head.bias, prior_logit)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, input_dim)
        seq_l = x.size(1)
        pos = torch.arange(seq_l, device=x.device).unsqueeze(0)
        h = self.input_proj(x) + self.pos_emb(pos)
        causal_mask = torch.triu(
            torch.ones(seq_l, seq_l, device=x.device, dtype=torch.bool), diagonal=1
        )
        h = self.encoder(h, mask=causal_mask)
        h = self.norm(h[:, -1, :])  # final causal state predicts next draw
        return self.head(h)


class CausalTransformerModel(BaseTotoModel):
    model_id = "causal_transformer"
    display_name = "PyTorch Causal Transformer"
    family = "Deep Learning"
    description = "2-layer causal self-attention Transformer encoder over rolling 24-draw multi-hot & additional-number sequences."
    needs_periodic_retrain = True

    def __init__(
        self,
        seq_len: int = 24,
        d_model: int = 48,
        nhead: int = 4,
        num_layers: int = 2,
        epochs: int = 10,
        batch_size: int = 128,
        lr: float = 2.0e-3,
        seed: int = 42,
    ) -> None:
        self.seq_len = seq_len
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self._net: Optional[_TotoCausalTransformerNet] = None

    def fit(
        self,
        history: DrawHistory,
        end_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> "CausalTransformerModel":
        if end_idx <= self.seq_len + 10:
            self._net = None
            return self

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        torch.set_num_threads(min(4, max(1, torch.get_num_threads())))

        tokens = _build_draw_tokens(history, end_idx)  # (end_idx, 101)
        targets = history.presence[:end_idx]  # (end_idx, 49)

        n_samples = end_idx - self.seq_len
        xs = np.lib.stride_tricks.sliding_window_view(tokens[:-1], self.seq_len, axis=0)
        # sliding_window_view returns (n_samples, input_dim, seq_len) -> transpose to (n_samples, seq_len, input_dim)
        xs = np.ascontiguousarray(np.transpose(xs, (0, 2, 1)))
        ys = np.ascontiguousarray(targets[self.seq_len:])

        x_tensor = torch.from_numpy(xs)
        y_tensor = torch.from_numpy(ys)

        net = _TotoCausalTransformerNet(
            input_dim=tokens.shape[1],
            d_model=self.d_model,
            nhead=self.nhead,
            num_layers=self.num_layers,
            seq_len=self.seq_len,
        )
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=2e-2)
        criterion = nn.BCEWithLogitsLoss()

        net.train()
        rng = np.random.default_rng(self.seed)
        for _ in range(self.epochs):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                optimizer.zero_grad(set_to_none=True)
                logits = net(x_tensor[idx])
                loss = criterion(logits, y_tensor[idx])
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()

        net.eval()
        self._net = net
        return self

    def predict_proba(
        self,
        history: DrawHistory,
        target_idx: int,
        feature_tensor: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if self._net is None or target_idx < self.seq_len:
            return np.full(NUM_BALLS, MAIN_PICK_COUNT / NUM_BALLS, dtype=np.float64)

        tokens = _build_draw_tokens(history, target_idx)
        window = tokens[target_idx - self.seq_len : target_idx]  # (L, 101)
        x_in = torch.from_numpy(np.ascontiguousarray(window)).unsqueeze(0)
        self._net.eval()
        with torch.no_grad():
            logits = self._net(x_in).squeeze(0)
            probs = torch.sigmoid(logits).cpu().numpy()
        return normalize_ball_probs(probs)
