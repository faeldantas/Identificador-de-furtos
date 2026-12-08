"""Detector de mãos (21 pontos) usando MediaPipe Tasks (HandLandmarker)."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Conexões anatômicas oficiais entre os 21 pontos da mão
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    # Polegar
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Indicador
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Médio
    (5, 9), (9, 10), (10, 11), (11, 12),
    # Anelar
    (9, 13), (13, 14), (14, 15), (15, 16),
    # Mínimo
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)


@dataclass
class DetectedHand:
    """Representa uma mão detectada em um frame."""

    landmarks_norm: np.ndarray  # Shape (21, 3) normalizado [0..1]
    landmarks_px: np.ndarray    # Shape (21, 2) em pixels (x, y)
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max) em pixels
    score: float


def ensure_hand_model(model_path: Path) -> Path:
    """Garante que o arquivo hand_landmarker.task exista localmente."""
    if not model_path.exists() or model_path.stat().st_size < 100_000:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Baixando modelo MediaPipe HandLandmarker para {model_path}...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("Download concluido.")
    return model_path


class HandDetector:
    """Extrai os 21 pontos de até N mãos em tempo real usando modo VIDEO."""

    def __init__(
        self,
        model_path: str | Path = "models/hand_landmarker.task",
        max_hands: int = 2,
        min_detection_confidence: float = 0.55,
        min_tracking_confidence: float = 0.55,
    ) -> None:
        resolved_path = ensure_hand_model(Path(model_path))
        # Lemos os bytes em Python para evitar problemas de caminhos com acentos no C++ no Windows
        model_bytes = resolved_path.read_bytes()

        base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts_ms = 0

    def detect(self, frame_bgr: np.ndarray) -> List[DetectedHand]:
        """Processa um frame BGR do OpenCV e retorna a lista de mãos detectadas."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # MediaPipe VIDEO exige timestamps inteiros estritamente crescentes
        now_ms = int((time.perf_counter() - self._t0) * 1000)
        ts_ms = max(self._last_ts_ms + 1, now_ms)
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        hands: List[DetectedHand] = []

        for idx, lm_list in enumerate(result.hand_landmarks):
            coords_norm = np.array([[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32)
            coords_px = np.column_stack(
                (
                    np.clip((coords_norm[:, 0] * w).astype(np.int32), 0, w - 1),
                    np.clip((coords_norm[:, 1] * h).astype(np.int32), 0, h - 1),
                )
            )

            pad = 18
            x_min = max(0, int(coords_px[:, 0].min()) - pad)
            y_min = max(0, int(coords_px[:, 1].min()) - pad)
            x_max = min(w - 1, int(coords_px[:, 0].max()) + pad)
            y_max = min(h - 1, int(coords_px[:, 1].max()) + pad)

            score = 1.0
            if idx < len(result.handedness) and result.handedness[idx]:
                score = float(result.handedness[idx][0].score)

            hands.append(
                DetectedHand(
                    landmarks_norm=coords_norm,
                    landmarks_px=coords_px,
                    bbox=(x_min, y_min, x_max, y_max),
                    score=score,
                )
            )

        return hands

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()

    def __enter__(self) -> "HandDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
