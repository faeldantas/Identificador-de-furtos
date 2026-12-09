"""Modelo de Deep Learning Temporal (PyTorch GRU) para prever ação de guardar no bolso.

Diferente do classificador da mão (que olhava apenas 1 frame estático), uma ação de furto
acontece AO LONGO DO TEMPO. Esta rede GRU recebe uma janela de T frames consecutivos
(shape: [T, 10]) e aprende a assinatura temporal do movimento:
  segurar objeto -> levar ao bolso -> objeto sumir -> retirar mão.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Deque

import numpy as np
import torch
import torch.nn as nn

from src.logic.pocket_predictor import NUM_TEMPORAL_FEATURES


class PocketGRU(nn.Module):
    """Rede Neural Recorrente (GRU) leve para classificação de sequências em tempo real."""

    def __init__(
        self,
        input_dim: int = NUM_TEMPORAL_FEATURES,
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Recebe tensor (batch, seq_len, input_dim) e retorna logits (batch, 1)."""
        out, _ = self.gru(x)
        last_step = out[:, -1, :]
        return self.classifier(last_step)


class PocketGRUInference:
    """Carrega models/pocket_gru.pt e calcula probabilidade de furto na janela atual."""

    def __init__(self, model_path: str | Path = "models/pocket_gru.pt") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo PyTorch GRU nao encontrado em {self.model_path}")

        checkpoint = torch.load(self.model_path, map_location="cpu", weights_only=True)
        self.seq_len: int = int(checkpoint.get("seq_len", 60))
        input_dim: int = int(checkpoint.get("input_dim", NUM_TEMPORAL_FEATURES))
        hidden_dim: int = int(checkpoint.get("hidden_dim", 32))

        self.model = PocketGRU(input_dim=input_dim, hidden_dim=hidden_dim)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.model.eval()

    def predict_proba(self, feature_window: Deque[np.ndarray]) -> float:
        """Retorna probabilidade [0..1] quando a janela tiver frames suficientes."""
        if len(feature_window) < self.seq_len:
            return 0.0

        seq = np.stack(list(feature_window)[-self.seq_len :], axis=0).astype(np.float32)
        tensor = torch.from_numpy(seq).unsqueeze(0)  # (1, T, 10)
        with torch.no_grad():
            logit = self.model(tensor)
            prob = float(torch.sigmoid(logit).item())
        return prob
