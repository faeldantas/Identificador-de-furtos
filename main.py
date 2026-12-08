"""Ponto de entrada do Identificador de Furtos (Passo 2: Mão Aberta vs. Mão Fechada)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from src.camera import WebcamStream
from src.detectors.hand_detector import HandDetector
from src.logic.hand_state import HandStateSmoother, classify_hand_landmarks
from src.utils.drawing import (
    COLOR_MUTED,
    color_for_hand_state,
    draw_hand_overlay,
    draw_hud,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identificador de Furtos com Visao Computacional"
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Indice da webcam (padrao: 0). Use 1 se tiver mais de uma camera.",
    )
    parser.add_argument("--width", type=int, default=1280, help="Largura alvo do video")
    parser.add_argument("--height", type=int, default=720, help="Altura alvo do video")
    parser.add_argument(
        "--max-hands",
        type=int,
        default=2,
        help="Numero maximo de maos rastreadas simultaneamente",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Desativa o espelhamento horizontal da imagem",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    window_name = "Identificador de Furtos - Passo 2 (Mao Aberta / Fechada)"
    model_path = PROJECT_ROOT / "models" / "hand_landmarker.task"

    print("Carregando modelo MediaPipe HandLandmarker...")
    smoother = HandStateSmoother(window_size=5)

    try:
        with (
            HandDetector(model_path=model_path, max_hands=args.max_hands) as hand_detector,
            WebcamStream(
                camera_index=args.camera,
                width=args.width,
                height=args.height,
                mirror=not args.no_mirror,
            ) as stream,
        ):
            w, h = stream.resolution
            print(
                f"Camera {args.camera} conectada ({w}x{h}). "
                "Abra e feche a mao na frente da camera! Pressione 'Q' ou 'ESC' para sair."
            )
            first_frame = True

            while True:
                ok, frame = stream.read()
                if not ok or frame is None:
                    print("Aviso: falha ao capturar frame da camera.")
                    break

                hands = hand_detector.detect(frame)
                smoother.reset_missing(len(hands))

                hud_text = "PASSO 2: MOSTRE A MAO PARA A CAMERA"
                hud_color = COLOR_MUTED

                for idx, hand in enumerate(hands):
                    raw_state = classify_hand_landmarks(hand.landmarks_px)
                    state = smoother.update(idx, raw_state)
                    draw_hand_overlay(frame, hand, state)

                    if idx == 0:
                        hud_text = (
                            f"PASSO 2: {state.state} ({state.open_fingers_count}/5 DEDOS)"
                        )
                        hud_color = color_for_hand_state(state.state)

                draw_hud(
                    frame,
                    fps=stream.fps,
                    status_text=hud_text,
                    status_color=hud_color,
                )
                cv2.imshow(window_name, frame)

                if first_frame:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                    first_frame = False

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except RuntimeError as err:
        print(f"\n[ERRO] {err}", file=sys.stderr)
        return 1
    finally:
        cv2.destroyAllWindows()

    print("Aplicacao encerrada.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
