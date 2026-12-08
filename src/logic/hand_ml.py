"""Wrapper de inferência em tempo real para o classificador supervisionado da mão."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import joblib
import numpy as np

from src.logic.hand_features import extract_hand_features

LABEL_TO_TEXT: Dict[int, str] = {
    0: "MAO FECHADA",
    1: "MAO ABERTA",
}


@dataclass
class MLPrediction:
    """Previsão retornada pelo modelo de Machine Learning."""

    state: str
    confidence: float  # Probabilidade entre 0.0 e 1.0


class HandMLClassifier:
    """Carrega o modelo salvo (.joblib) e executa previsões frame a frame."""

    def __init__(self, model_path: str | Path = "models/hand_classifier.joblib") -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Modelo ML nao encontrado em: {self.model_path}")

        artifact = joblib.load(self.model_path)
        self.model = artifact["model"]
        self.label_map: Dict[int, str] = artifact.get("label_map", LABEL_TO_TEXT)

    def predict(self, landmarks_px: np.ndarray) -> MLPrediction:
        """Extrai as 52 features da mão e retorna classe + confiança."""
        features = extract_hand_features(landmarks_px).reshape(1, -1)
        probs = self.model.predict_proba(features)[0]
        best_idx = int(np.argmax(probs))
        pred_class = int(self.model.classes_[best_idx])
        confidence = float(probs[best_idx])
        state = self.label_map.get(pred_class, str(pred_class))
        return MLPrediction(state=state, confidence=confidence)
