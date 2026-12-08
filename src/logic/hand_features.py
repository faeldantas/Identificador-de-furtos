"""Engenharia de atributos (Feature Engineering) dos 21 pontos da mão.

Transforma coordenadas brutas em pixels (que dependem de onde a mão está na tela
e da distância até a câmera) em um vetor numérico invariante à posição e escala.
"""

from __future__ import annotations

from typing import List

import numpy as np

FINGERTIP_IDS = (
    ("thumb", 4),
    ("index", 8),
    ("middle", 12),
    ("ring", 16),
    ("pinky", 20),
)

JOINT_TRIPLETS = (
    ("thumb", 1, 2, 4),
    ("index", 5, 6, 8),
    ("middle", 9, 10, 12),
    ("ring", 13, 14, 16),
    ("pinky", 17, 18, 20),
)


def get_feature_names() -> List[str]:
    """Retorna os nomes legíveis das 52 features geradas para cada mão."""
    names: List[str] = []
    for i in range(21):
        names.append(f"rel_x_{i}")
        names.append(f"rel_y_{i}")
    for finger_name, _ in FINGERTIP_IDS:
        names.append(f"dist_wrist_{finger_name}_tip")
    for finger_name, _, _, _ in JOINT_TRIPLETS:
        names.append(f"angle_{finger_name}")
    return names


def _angle_norm(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Ângulo A-B-C normalizado no intervalo [0, 1] (0° -> 0.0, 180° -> 1.0)."""
    ba = a - b
    bc = c - b
    denom = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if denom < 1e-6:
        return 0.0
    cos_val = float(np.clip(np.dot(ba, bc) / denom, -1.0, 1.0))
    return float(np.arccos(cos_val) / np.pi)


def extract_hand_features(landmarks_px: np.ndarray) -> np.ndarray:
    """Converte os 21 pontos (shape 21x2) em um vetor 1D de 52 features normalizadas.

    Etapas da normalização:
    1. Translação: subtrai a posição do pulso (ponto 0), tornando o pulso (0, 0).
    2. Escala anatômica: divide pelo tamanho rígido da palma (distância pulso -> base
       do dedo médio ou largura da palma), tornando os valores independentes da
       distância da mão até a câmera.
    3. Enriquecimento geométrico: adiciona 5 distâncias ponta-pulso e 5 ângulos articulares.
    """
    pts = landmarks_px.astype(np.float32)
    wrist = pts[0]

    # 1. Centralização no pulso (invariância à posição X/Y na tela)
    centered = pts - wrist

    # 2. Escala rígida da palma (invariância à distância até a webcam)
    palm_length = float(np.linalg.norm(pts[9] - wrist))
    palm_width = float(np.linalg.norm(pts[5] - pts[17]))
    palm_scale = max(palm_length, palm_width, 1.0)

    normalized_coords = (centered / palm_scale).reshape(-1)  # 42 valores

    # 3. Distâncias normalizadas das 5 pontas ao pulso (5 valores)
    tip_distances = np.array(
        [float(np.linalg.norm(pts[idx] - wrist)) / palm_scale for _, idx in FINGERTIP_IDS],
        dtype=np.float32,
    )

    # 4. Ângulos normalizados [0..1] das 5 articulações principais (5 valores)
    joint_angles = np.array(
        [_angle_norm(pts[a], pts[b], pts[c]) for _, a, b, c in JOINT_TRIPLETS],
        dtype=np.float32,
    )

    return np.concatenate([normalized_coords, tip_distances, joint_angles]).astype(
        np.float32
    )
