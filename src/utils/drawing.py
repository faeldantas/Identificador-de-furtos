"""Utilitários visuais (HUD, textos e indicadores) sobre os frames do OpenCV."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

# Cores no padrão BGR do OpenCV
COLOR_BG = (20, 20, 20)
COLOR_WHITE = (245, 245, 245)
COLOR_GREEN = (80, 220, 100)
COLOR_YELLOW = (60, 210, 255)
COLOR_RED = (60, 70, 240)
COLOR_MUTED = (180, 180, 180)


def draw_hud(
    frame: np.ndarray,
    fps: float,
    status_text: str = "PASSO 1: CAMERA ATIVA",
    status_color: Tuple[int, int, int] = COLOR_GREEN,
) -> np.ndarray:
    """Desenha uma barra superior translúcida com FPS, status atual e atalho de saída.

    Nota: cv2.putText suporta apenas caracteres ASCII padrão; evite acentos nos textos da tela.
    """
    h, w = frame.shape[:2]
    overlay = frame.copy()

    # Barra superior escura
    bar_height = 52
    cv2.rectangle(overlay, (0, 0), (w, bar_height), COLOR_BG, thickness=-1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    # Indicador de FPS à esquerda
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

    # Status principal centralizado/destacado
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

    # Instrução de saída à direita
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
