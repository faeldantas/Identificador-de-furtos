"""Utilitários visuais (HUD, mão, corpo/bolsos e objetos YOLO) sobre frames do OpenCV."""

from __future__ import annotations

from typing import Set, Tuple

import cv2
import numpy as np

from src.detectors.hand_detector import HAND_CONNECTIONS, DetectedHand
from src.detectors.object_tracker import TrackedObject
from src.detectors.pose_detector import UPPER_BODY_CONNECTIONS, DetectedBody
from src.logic.hand_state import HandStateResult
from src.logic.pocket_predictor import PocketPredictionOutput

# Cores no padrão BGR do OpenCV
COLOR_BG = (20, 20, 20)
COLOR_WHITE = (245, 245, 245)
COLOR_GREEN = (80, 220, 100)
COLOR_YELLOW = (40, 215, 255)
COLOR_ORANGE = (30, 145, 255)
COLOR_RED = (60, 70, 240)
COLOR_CYAN = (235, 200, 50)
COLOR_PERSONAL = (230, 145, 210)  # Lilás/azul claro para itens pessoais ignorados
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
    status_text: str = "SISTEMA ATIVO",
    status_color: Tuple[int, int, int] = COLOR_WHITE,
) -> np.ndarray:
    """Desenha barra superior translúcida com FPS, status atual e atalho de saída."""
    h, w = frame.shape[:2]
    overlay = frame.copy()

    bar_height = 52
    cv2.rectangle(overlay, (0, 0), (w, bar_height), COLOR_BG, thickness=-1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(
        frame,
        f"FPS: {fps:4.1f}",
        (16, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        COLOR_YELLOW,
        2,
        cv2.LINE_AA,
    )

    cv2.putText(
        frame,
        status_text,
        (160, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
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


def draw_footer(frame: np.ndarray, text: str, color: Tuple[int, int, int] = COLOR_MUTED) -> None:
    """Desenha barra inferior informativa."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 38), (w, h), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(
        frame, text, (16, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1, cv2.LINE_AA
    )


def draw_hand_overlay(
    frame: np.ndarray,
    hand: DetectedHand,
    state_result: HandStateResult,
    custom_label: str | None = None,
) -> np.ndarray:
    """Desenha as conexões dos 21 pontos, caixa delimitadora e rótulo de estado da mão."""
    accent = color_for_hand_state(state_result.state)
    pts = hand.landmarks_px

    for start_idx, end_idx in HAND_CONNECTIONS:
        p1 = (int(pts[start_idx, 0]), int(pts[start_idx, 1]))
        p2 = (int(pts[end_idx, 0]), int(pts[end_idx, 1]))
        cv2.line(frame, p1, p2, accent, 2, cv2.LINE_AA)

    for idx, (x, y) in enumerate(pts):
        radius = 6 if idx in FINGERTIP_INDICES else 4
        cv2.circle(frame, (int(x), int(y)), radius + 2, accent, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(x), int(y)), radius - 1, COLOR_WHITE, -1, cv2.LINE_AA)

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


def draw_body_and_pockets(
    frame: np.ndarray,
    body: DetectedBody,
    active_pockets: Set[str],
) -> None:
    """Desenha o esqueleto superior, âncoras das mãos e as zonas dinâmicas dos bolsos."""
    h, w = frame.shape[:2]
    pts = body.landmarks_px
    vis = body.visibility

    # 1. Linhas discretas do tronco e braços
    for a, b in UPPER_BODY_CONNECTIONS:
        if vis[a] >= 0.25 and vis[b] >= 0.25:
            p1 = (int(np.clip(pts[a, 0], 0, w - 1)), int(np.clip(pts[a, 1], 0, h - 1)))
            p2 = (int(np.clip(pts[b, 0], 0, w - 1)), int(np.clip(pts[b, 1], 0, h - 1)))
            cv2.line(frame, p1, p2, (140, 140, 140), 2, cv2.LINE_AA)

    # 2. Zonas dos bolsos (translúcidas)
    overlay = frame.copy()
    for pocket in body.pockets:
        x1, y1, x2, y2 = pocket.bbox
        is_active = pocket.name in active_pockets
        fill_color = COLOR_ORANGE if is_active else COLOR_CYAN
        cv2.rectangle(overlay, (x1, y1), (x2, y2), fill_color, -1)

    cv2.addWeighted(overlay, 0.22, frame, 0.78, 0, frame)

    for pocket in body.pockets:
        x1, y1, x2, y2 = pocket.bbox
        is_active = pocket.name in active_pockets
        border_color = COLOR_ORANGE if is_active else COLOR_CYAN
        cv2.rectangle(frame, (x1, y1), (x2, y2), border_color, 2, cv2.LINE_AA)

        tag = f"{pocket.name} [MAO]" if is_active else pocket.name
        cv2.putText(
            frame,
            tag,
            (x1 + 6, max(68, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            border_color,
            2,
            cv2.LINE_AA,
        )

    # 3. Âncoras de preensão das mãos (centro da palma, pontas dos dedos e estado aberta/fechada)
    for hand in body.hands:
        if not hand.visible:
            continue
        cx, cy = hand.center_px
        hand_color = (
            color_for_hand_state(hand.hand_state) if hand.hand_state is not None else COLOR_YELLOW
        )
        cv2.circle(frame, (cx, cy), 10, hand_color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 3, COLOR_WHITE, -1, cv2.LINE_AA)
        for fx, fy in hand.finger_pts:
            cv2.circle(frame, (int(fx), int(fy)), 4, hand_color, -1, cv2.LINE_AA)

        state_short = ""
        if hand.hand_state == "MAO ABERTA":
            state_short = " [ABERTA]"
        elif hand.hand_state == "MAO FECHADA":
            state_short = " [FECHADA]"
        elif hand.hand_state == "SEMI-ABERTA":
            state_short = " [SEMI]"

        cv2.putText(
            frame,
            f"{hand.name}{state_short}",
            (cx + 14, cy + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            hand_color,
            1,
            cv2.LINE_AA,
        )


def draw_tracked_object(
    frame: np.ndarray,
    obj: TrackedObject,
    is_held: bool = False,
    in_pocket: bool = False,
    holder_pt: Tuple[int, int] | None = None,
) -> None:
    """Desenha caixa, ID de rastreamento do YOLO/ByteTrack e vínculo com a mão."""
    x1, y1, x2, y2 = obj.bbox

    if obj.is_personal:
        color = COLOR_PERSONAL
        prefix = "[PESSOAL] "
    elif in_pocket:
        color = COLOR_RED
        prefix = "[NO BOLSO] "
    elif is_held:
        color = COLOR_YELLOW
        prefix = "[NA MAO] "
    else:
        color = COLOR_GREEN
        prefix = ""

    if holder_pt is not None:
        cv2.line(frame, holder_pt, obj.center, color, 2, cv2.LINE_AA)

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    label = f"{prefix}#{obj.track_id} {obj.label} ({obj.confidence * 100:.0f}%)"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
    ly2 = max(y1, th + 66)
    ly1 = ly2 - th - 12

    cv2.rectangle(frame, (x1, ly1), (x1 + tw + 12, ly2), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 6, ly2 - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.56,
        COLOR_BG,
        2,
        cv2.LINE_AA,
    )


def color_for_risk(risk: float) -> Tuple[int, int, int]:
    """Mapeia o índice de risco [0..1] para cor BGR (verde -> amarelo -> laranja -> vermelho)."""
    if risk >= 0.85:
        return COLOR_RED
    if risk >= 0.60:
        return COLOR_ORANGE
    if risk >= 0.25:
        return COLOR_YELLOW
    return COLOR_GREEN


def draw_risk_panel(
    frame: np.ndarray,
    pred: PocketPredictionOutput,
    gru_prob: float | None = None,
) -> None:
    """Desenha painel lateral com barra de Risco de Furto (0-100%), contador e banner de alerta."""
    h, w = frame.shape[:2]
    effective_risk = max(pred.risk_score, gru_prob) if gru_prob is not None else pred.risk_score
    bar_color = color_for_risk(effective_risk)

    # 1. Caixa translúcida do Medidor de Risco no canto superior esquerdo (abaixo do HUD)
    panel_w = 330
    panel_h = 92 if gru_prob is not None else 72
    x1, y1 = 16, 64
    x2, y2 = x1 + panel_w, y1 + panel_h

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), bar_color, 1, cv2.LINE_AA)

    pct = int(round(effective_risk * 100))
    title = f"RISCO DE FURTO: {pct:3d}%  |  Alertas: {pred.total_events}"
    cv2.putText(
        frame, title, (x1 + 12, y1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.54, COLOR_WHITE, 1, cv2.LINE_AA
    )

    # Barra de progresso
    bx1, by1 = x1 + 12, y1 + 36
    bx2, by2 = x2 - 12, y1 + 54
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), (55, 55, 55), -1)
    fill_w = int((bx2 - bx1) * float(np.clip(effective_risk, 0.0, 1.0)))
    if fill_w > 0:
        cv2.rectangle(frame, (bx1, by1), (bx1 + fill_w, by2), bar_color, -1)
    cv2.rectangle(frame, (bx1, by1), (bx2, by2), COLOR_MUTED, 1)

    if gru_prob is not None:
        gru_txt = f"Rede Neural Temporal (GRU): {gru_prob * 100:4.1f}%"
        cv2.putText(
            frame,
            gru_txt,
            (x1 + 12, y1 + 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            COLOR_CYAN,
            1,
            cv2.LINE_AA,
        )

    # 2. Banner e moldura vermelha quando um possível furto é confirmado
    if pred.alert_active:
        cv2.rectangle(frame, (3, 3), (w - 4, h - 4), COLOR_RED, 6)

        banner_msg = f"ALERTA: {pred.summary_text}"
        (tw, th), _ = cv2.getTextSize(banner_msg, cv2.FONT_HERSHEY_SIMPLEX, 0.80, 2)
        cx = w // 2
        bw1 = max(16, cx - tw // 2 - 22)
        bw2 = min(w - 16, cx + tw // 2 + 22)
        bh1, bh2 = 66, 66 + th + 26

        b_overlay = frame.copy()
        cv2.rectangle(b_overlay, (bw1, bh1), (bw2, bh2), COLOR_RED, -1)
        cv2.addWeighted(b_overlay, 0.88, frame, 0.12, 0, frame)
        cv2.rectangle(frame, (bw1, bh1), (bw2, bh2), COLOR_WHITE, 2)

        cv2.putText(
            frame,
            banner_msg,
            (bw1 + 20, bh2 - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            COLOR_WHITE,
            2,
            cv2.LINE_AA,
        )
