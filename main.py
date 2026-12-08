"""Ponto de entrada do Identificador de Furtos (Passos 2 e 3: Geometria + Modelo ML)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from src.camera import WebcamStream
from src.detectors.hand_detector import HandDetector
from src.logic.hand_ml import HandMLClassifier
from src.logic.hand_state import HandStateResult, HandStateSmoother, classify_hand_landmarks
from src.utils.drawing import (
    COLOR_BG,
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


def draw_mode_footer(frame, has_ml: bool, use_ml: bool) -> None:
    """Exibe no rodapé qual motor está ativo (ML vs Geométrico) e como alternar."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - 38), (w, h), COLOR_BG, -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    if has_ml:
        mode_name = "MODELO TREINADO (RandomForest)" if use_ml else "REGRA GEOMETRICA"
        msg = f"Modo ativo: {mode_name}   |   Pressione [M] para alternar ML <-> Geometrico"
    else:
        msg = (
            "Modo ativo: REGRA GEOMETRICA   |   "
            "Para ativar o ML: rode collect_hand_data.py e train_hand_model.py"
        )
    cv2.putText(
        frame, msg, (16, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, COLOR_MUTED, 1, cv2.LINE_AA
    )


def main() -> int:
    args = parse_args()
    window_name = "Identificador de Furtos - Mao Aberta / Fechada (GEO + ML)"
    hand_model_path = PROJECT_ROOT / "models" / "hand_landmarker.task"
    ml_model_path = PROJECT_ROOT / "models" / "hand_classifier.joblib"

    ml_classifier: HandMLClassifier | None = None
    if ml_model_path.exists():
        ml_classifier = HandMLClassifier(ml_model_path)
        print(f"Modelo ML carregado de: {ml_model_path}")
    else:
        print(
            "Nota: modelo ML ainda nao treinado (usando Regra Geometrica). "
            "Use collect_hand_data.py e train_hand_model.py para treinar o seu!"
        )

    use_ml = ml_classifier is not None
    smoother = HandStateSmoother(window_size=5)

    try:
        with (
            HandDetector(model_path=hand_model_path, max_hands=args.max_hands) as hand_detector,
            WebcamStream(
                camera_index=args.camera,
                width=args.width,
                height=args.height,
                mirror=not args.no_mirror,
            ) as stream,
        ):
            w, h = stream.resolution
            print(f"Camera {args.camera} conectada ({w}x{h}). Pressione 'Q' ou 'ESC' para sair.")
            first_frame = True

            while True:
                ok, frame = stream.read()
                if not ok or frame is None:
                    print("Aviso: falha ao capturar frame da camera.")
                    break

                hands = hand_detector.detect(frame)
                smoother.reset_missing(len(hands))

                tag = "[ML]" if (use_ml and ml_classifier is not None) else "[GEO]"
                hud_text = f"{tag} MOSTRE A MAO PARA A CAMERA"
                hud_color = COLOR_MUTED

                for idx, hand in enumerate(hands):
                    geo_state = classify_hand_landmarks(hand.landmarks_px)

                    if use_ml and ml_classifier is not None:
                        pred = ml_classifier.predict(hand.landmarks_px)
                        raw_res = HandStateResult(
                            state=pred.state,
                            open_fingers_count=geo_state.open_fingers_count,
                            fingers_open=geo_state.fingers_open,
                        )
                        smoothed = smoother.update(idx, raw_res)
                        box_label = f"[ML] {smoothed.state} ({pred.confidence * 100:.0f}%)"
                    else:
                        smoothed = smoother.update(idx, geo_state)
                        box_label = (
                            f"[GEO] {smoothed.state} ({smoothed.open_fingers_count}/5 dedos)"
                        )

                    draw_hand_overlay(frame, hand, smoothed, custom_label=box_label)

                    if idx == 0:
                        hud_text = box_label
                        hud_color = color_for_hand_state(smoothed.state)

                draw_hud(frame, fps=stream.fps, status_text=hud_text, status_color=hud_color)
                draw_mode_footer(frame, has_ml=ml_classifier is not None, use_ml=use_ml)
                cv2.imshow(window_name, frame)

                if first_frame:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                    first_frame = False

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("m"), ord("M")) and ml_classifier is not None:
                    use_ml = not use_ml
                    smoother.reset_missing(0)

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
