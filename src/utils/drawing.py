"""Utilitários visuais (HUD, esqueleto da mão e alertas) sobre os frames do OpenCV."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

from src.detectors.hand_detector import HAND_CONNECTIONS, DetectedHand
from src.logic.hand_state import HandStateResult

# Cores no padrão BGR do OpenCV
COLOR_BG = (20, 20, 20)
COLOR_WHITE = (245, 245, 245)
COLOR_GREEN = (80, 220, 100)
COLOR_YELLOW = (60, 210, 255)
COLOR_RED = (60, 70, 240)
COLOR_MUTED = (180, 180, 180)

FINGERTIP_INDICES = {4, 8, 12, 16, 20}


def color_for_hand_state(state: str) -> Tuple[int, int, int]:
    """Retorna a cor BGR correspondente ao estado da mão."""
    if state == "MAO ABERTA":
        return COLOR_GREEN
    if state == "MAO FECHADA":
        return COLOR_RED
    return COLOR_YELLOW


def draw_hud(
    frame: np.ndarray,
    fps: float,
    status_text: str = "PASSO 2: MOSTRE A MAO",
    status_color: Tuple[int, int, int] = COLOR_WHITE,
) -> np.ndarray:
    """Desenha uma barra superior translúcida com FPS, status atual e atalho de saída.

    Nota: cv2.putText suporta apenas caracteres ASCII padrão; evite acentos nos textos da tela.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    bar_height = 52
    cv2.rectangle(overlay, (0, 0), (w, bar_height), COLOR_BG, thickness=-1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    fps_label = f"FPS: {fps:4.1f}"
    cv2.putText(
        frame,
        fps_label,
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        COLOR_YELLOW,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        status_text,
        (165, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        status_color,
        2,
        cv2.LINE_AA,
    )

    quit_hint = "[Q / ESC] Sair"
    (tw, _), _ = cv2.getTextSize(quit_hint, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.putText(
        frame,
        quit_hint,
        (max(16, w - tw - 16), 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        COLOR_MUTED,
        1,
        cv2.LINE_AA,
    )

    return frame


def draw_hand_overlay(
    frame: np.ndarray,
    hand: DetectedHand,
    state_result: HandStateResult,
    custom_label: str | None = None,
) -> np.ndarray:
    """Desenha as conexões dos 21 pontos, caixa delimitadora e rótulo de estado da mão."""
    accent = color_for_hand_state(state_result.state)
    pts = hand.landmarks_px

    # 1. Linhas do esqueleto da mão
    for start_idx, end_idx in HAND_CONNECTIONS:
        p1 = (int(pts[start_idx, 0]), int(pts[start_idx, 1]))
        p2 = (int(pts[end_idx, 0]), int(pts[end_idx, 1]))
        cv2.line(frame, p1, p2, accent, 2, cv2.LINE_AA)

    # 2. Articulações (destaca as pontas dos 5 dedos)
    for idx, (x, y) in enumerate(pts):
        radius = 6 if idx in FINGERTIP_INDICES else 4
        cv2.circle(frame, (int(x), int(y)), radius + 2, accent, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(x), int(y)), radius - 1, COLOR_WHITE, -1, cv2.LINE_AA)

    # 3. Caixa delimitadora e etiqueta com estado
    x1, y1, x2, y2 = hand.bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), accent, 2, cv2.LINE_AA)

    label = (
        custom_label
        if custom_label is not None
        else f"{state_result.state} ({state_result.open_fingers_count}/5 dedos)"
    )
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    label_y2 = max(y1, th + 68)
    label_y1 = label_y2 - th - 14

    cv2.rectangle(frame, (x1, label_y1), (x1 + tw + 16, label_y2), accent, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 8, label_y2 - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        COLOR_BG,
        2,
        cv2.LINE_AA,
    )

    return frame
