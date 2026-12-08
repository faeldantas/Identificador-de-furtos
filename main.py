"""Ponto de entrada do Identificador de Furtos (Passo 1: Teste de Câmera e FPS)."""

from __future__ import annotations

import argparse
import sys

import cv2

from src.camera import WebcamStream
from src.utils.drawing import draw_hud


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
        "--no-mirror",
        action="store_true",
        help="Desativa o espelhamento horizontal da imagem",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    window_name = "Identificador de Furtos - Visao Computacional"

    print("Iniciando webcam... Pressione 'Q' ou 'ESC' na janela de video para encerrar.")
    try:
        with WebcamStream(
            camera_index=args.camera,
            width=args.width,
            height=args.height,
            mirror=not args.no_mirror,
        ) as stream:
            w, h = stream.resolution
            print(f"Camera {args.camera} conectada ({w}x{h}).")
            first_frame = True

            while True:
                ok, frame = stream.read()
                if not ok or frame is None:
                    print("Aviso: falha ao capturar frame da camera.")
                    break

                draw_hud(frame, fps=stream.fps, status_text="PASSO 1: CAMERA PRONTA")
                cv2.imshow(window_name, frame)

                if first_frame:
                    # Traz a janela para a frente do editor ao abrir no Windows
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                    first_frame = False

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # 'q', 'Q' ou ESC
                    break

                # Encerra também caso o usuário feche a janela no 'X'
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
