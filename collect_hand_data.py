"""Etapa 1 da Pipeline de ML: Coleta e Rotulagem de Dados pela Webcam.

Como usar:
- Mostre sua mão para a câmera.
- Pressione [1] para iniciar/pausar gravação contínua de MAO ABERTA.
- Pressione [2] para iniciar/pausar gravação contínua de MAO FECHADA.
- Pressione [ESPACO] para pausar a gravação.
- Mova, gire e afaste/aproxime a mão enquanto grava (~100 a 200 amostras de cada).
- Pressione [Q] ou [ESC] para salvar o dataset em CSV e sair.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np

from src.camera import WebcamStream
from src.detectors.hand_detector import HAND_CONNECTIONS, DetectedHand, HandDetector
from src.logic.hand_features import extract_hand_features, get_feature_names
from src.utils.drawing import (
    COLOR_BG,
    COLOR_GREEN,
    COLOR_MUTED,
    COLOR_RED,
    COLOR_WHITE,
    COLOR_YELLOW,
    draw_hud,
)

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw_sequences" / "hand_dataset.csv"

LABELS = {
    0: "MAO_FECHADA",
    1: "MAO_ABERTA",
}


def count_existing_samples(csv_path: Path) -> Dict[int, int]:
    """Conta quantas amostras já existem salvas no CSV de sessões anteriores."""
    counts = {0: 0, 1: 0}
    if not csv_path.exists():
        return counts
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            lbl = int(row["label"])
            if lbl in counts:
                counts[lbl] += 1
    return counts


def append_samples_to_csv(csv_path: Path, rows: List[List[float | int | str]]) -> None:
    """Salva as novas amostras coletadas no arquivo CSV."""
    if not rows:
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    header = ["label", "label_name"] + get_feature_names()

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(header)
        writer.writerows(rows)


def draw_skeleton_simple(
    frame: np.ndarray, hand: DetectedHand, color: tuple[int, int, int]
) -> None:
    pts = hand.landmarks_px
    for s, e in HAND_CONNECTIONS:
        cv2.line(
            frame,
            (int(pts[s, 0]), int(pts[s, 1])),
            (int(pts[e, 0]), int(pts[e, 1])),
            color,
            2,
            cv2.LINE_AA,
        )
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), 4, COLOR_WHITE, -1, cv2.LINE_AA)


def draw_collection_footer(
    frame: np.ndarray,
    counts: Dict[int, int],
    active_label: int | None,
) -> None:
    """Desenha painel inferior com instruções e contagem de amostras por classe."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 84), (w, h), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    c_open = counts[1]
    c_closed = counts[0]
    stats = f"Amostras -> [1] ABERTA: {c_open}   |   [2] FECHADA: {c_closed}   (Meta: ~150 cada)"
    controls = (
        "Controles: [1] Gravar ABERTA | [2] Gravar FECHADA | [ESPACO] Pausar | [Q] Salvar e Sair"
    )

    stat_color = (
        COLOR_GREEN
        if active_label == 1
        else (COLOR_RED if active_label == 0 else COLOR_YELLOW)
    )
    cv2.putText(
        frame, stats, (16, h - 48), cv2.FONT_HERSHEY_SIMPLEX, 0.65, stat_color, 2, cv2.LINE_AA
    )
    cv2.putText(
        frame, controls, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_MUTED, 1, cv2.LINE_AA
    )


def main() -> int:
    window_name = "Coleta de Dados ML - Mao Aberta vs Fechada"
    model_path = PROJECT_ROOT / "models" / "hand_landmarker.task"

    existing = count_existing_samples(DATASET_PATH)
    session_rows: List[List[float | int | str]] = []
    session_counts = {0: 0, 1: 0}
    active_label: int | None = None  # None = pausado, 1 = aberta, 0 = fechada

    print("=== COLETA DE DADOS PARA MACHINE LEARNING ===")
    print(" [1] Alternar gravacao de MAO ABERTA")
    print(" [2] Alternar gravacao de MAO FECHADA")
    print(" [ESPACO] Pausar gravacao")
    print(" [Q / ESC] Salvar CSV e encerrar\n")

    with (
        HandDetector(model_path=model_path, max_hands=1) as detector,
        WebcamStream(camera_index=0) as stream,
    ):
        first_frame = True
        while True:
            ok, frame = stream.read()
            if not ok or frame is None:
                break

            hands = detector.detect(frame)

            if active_label is None:
                hud_text = "COLETA PAUSADA - PRESSIONE [1] ABERTA OU [2] FECHADA"
                hud_color = COLOR_MUTED
            elif active_label == 1:
                hud_text = "[REC] GRAVANDO: MAO ABERTA (MOVA A MAO!)"
                hud_color = COLOR_GREEN
            else:
                hud_text = "[REC] GRAVANDO: MAO FECHADA (MOVA A MAO!)"
                hud_color = COLOR_RED

            if hands:
                hand = hands[0]
                skel_color = hud_color if active_label is not None else COLOR_YELLOW
                draw_skeleton_simple(frame, hand, skel_color)

                if active_label is not None:
                    feats = extract_hand_features(hand.landmarks_px)
                    row: List[float | int | str] = [
                        active_label,
                        LABELS[active_label],
                        *[round(float(v), 6) for v in feats],
                    ]
                    session_rows.append(row)
                    session_counts[active_label] += 1
            elif active_label is not None:
                hud_text = "AGUARDANDO MAO NA CAMERA PARA GRAVAR..."
                hud_color = COLOR_YELLOW

            total_counts = {
                0: existing[0] + session_counts[0],
                1: existing[1] + session_counts[1],
            }
            draw_hud(frame, fps=stream.fps, status_text=hud_text, status_color=hud_color)
            draw_collection_footer(frame, counts=total_counts, active_label=active_label)

            cv2.imshow(window_name, frame)
            if first_frame:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                first_frame = False

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1"):
                active_label = None if active_label == 1 else 1
            elif key == ord("2"):
                active_label = None if active_label == 0 else 0
            elif key == ord(" "):
                active_label = None

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    cv2.destroyAllWindows()

    if session_rows:
        append_samples_to_csv(DATASET_PATH, session_rows)
        print(f"\nSalvas {len(session_rows)} novas amostras em: {DATASET_PATH}")
        print(
            f"Total acumulado -> MAO ABERTA: {existing[1] + session_counts[1]} | "
            f"MAO FECHADA: {existing[0] + session_counts[0]}"
        )
        print("Agora execute: .\\.venv\\Scripts\\python.exe train_hand_model.py")
    else:
        print("\nNenhuma amostra nova gravada nesta sessao.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
