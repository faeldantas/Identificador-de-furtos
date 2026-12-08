"""Classificação geométrica de Mão Aberta vs. Mão Fechada a partir dos 21 pontos."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, Tuple

import numpy as np

FINGER_NAMES = ("Polegar", "Indicador", "Medio", "Anelar", "Minimo")

# Índices (MCP, PIP, TIP) para os 4 dedos longos no MediaPipe
LONG_FINGERS: Tuple[Tuple[str, int, int, int], ...] = (
    ("Indicador", 5, 6, 8),
    ("Medio", 9, 10, 12),
    ("Anelar", 13, 14, 16),
    ("Minimo", 17, 18, 20),
)


@dataclass
class HandStateResult:
    """Resultado da análise de estado de uma mão."""

    state: str  # "MAO ABERTA", "MAO FECHADA" ou "SEMI-ABERTA"
    open_fingers_count: int
    fingers_open: Dict[str, bool]


def _joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Calcula o ângulo (em graus, 0..180) formado no vértice B pelos pontos A-B-C."""
    ba = a - b
    bc = c - b
    norm_product = float(np.linalg.norm(ba) * np.linalg.norm(bc))
    if norm_product < 1e-6:
        return 0.0
    cos_angle = float(np.clip(np.dot(ba, bc) / norm_product, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_angle)))


def classify_hand_landmarks(landmarks_px: np.ndarray) -> HandStateResult:
    """Classifica se a mão está aberta ou fechada de forma invariante à distância e rotação.

    Usa coordenadas 2D em pixels (shape 21x2) combinando distância radial ao pulso
    e ângulo de abertura das articulações.
    """
    pts = landmarks_px.astype(np.float32)
    wrist = pts[0]
    index_mcp = pts[5]
    pinky_mcp = pts[17]

    fingers_open: Dict[str, bool] = {}

    # 1. Polegar: verifica alinhamento (CMC[1] -> MCP[2] -> IP[3] -> TIP[4])
    # e afastamento da ponta do polegar em relação à base do dedo mínimo (17).
    thumb_angle = _joint_angle_deg(pts[1], pts[2], pts[4])
    thumb_ip_angle = _joint_angle_deg(pts[2], pts[3], pts[4])
    dist_tip_pinky = float(np.linalg.norm(pts[4] - pinky_mcp))
    dist_ip_pinky = float(np.linalg.norm(pts[3] - pinky_mcp))
    dist_tip_index = float(np.linalg.norm(pts[4] - index_mcp))
    palm_width = max(1.0, float(np.linalg.norm(index_mcp - pinky_mcp)))

    thumb_is_open = (
        thumb_angle > 135.0
        and thumb_ip_angle > 135.0
        and dist_tip_pinky > dist_ip_pinky * 1.04
        and (dist_tip_index / palm_width) > 0.55
    )
    fingers_open["Polegar"] = bool(thumb_is_open)

    # 2. Indicador, Médio, Anelar e Mínimo:
    # Dedo aberto = ponta mais distante do pulso que a articulação PIP + articulação reta (>130°).
    for name, mcp_idx, pip_idx, tip_idx in LONG_FINGERS:
        mcp = pts[mcp_idx]
        pip = pts[pip_idx]
        tip = pts[tip_idx]

        dist_tip_wrist = float(np.linalg.norm(tip - wrist))
        dist_pip_wrist = float(np.linalg.norm(pip - wrist))
        pip_angle = _joint_angle_deg(mcp, pip, tip)

        is_open = (dist_tip_wrist > dist_pip_wrist * 1.06) and (pip_angle > 130.0)
        fingers_open[name] = bool(is_open)

    open_count = sum(1 for v in fingers_open.values() if v)

    if open_count >= 4:
        state = "MAO ABERTA"
    elif open_count <= 1:
        state = "MAO FECHADA"
    else:
        state = "SEMI-ABERTA"

    return HandStateResult(
        state=state,
        open_fingers_count=open_count,
        fingers_open=fingers_open,
    )


class HandStateSmoother:
    """Suaviza a classificação ao longo de poucos frames para evitar oscilação visual."""

    def __init__(self, window_size: int = 5) -> None:
        self._history: Dict[int, Deque[str]] = {}
        self.window_size = window_size

    def update(self, hand_index: int, raw_result: HandStateResult) -> HandStateResult:
        if hand_index not in self._history:
            self._history[hand_index] = deque(maxlen=self.window_size)
        buf = self._history[hand_index]
        buf.append(raw_result.state)

        smoothed_state = Counter(buf).most_common(1)[0][0]
        return HandStateResult(
            state=smoothed_state,
            open_fingers_count=raw_result.open_fingers_count,
            fingers_open=raw_result.fingers_open,
        )

    def reset_missing(self, active_count: int) -> None:
        for k in list(self._history.keys()):
            if k >= active_count:
                del self._history[k]
