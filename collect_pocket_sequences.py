"""Coleta de Clipes Temporais (60 frames por ação) para treinar a Rede Neural PyTorch GRU.

Como funciona:
- Cada amostra é um CLIPE DE MOVIMENTO de 60 frames consecutivos (~3 a 4 segundos),
  tempo confortável para pegar um produto, levar ao bolso e retirar a mão vazia.
- Dê um clique na janela da câmera e pressione:
  [1] Gravar 1 clipe de GUARDANDO PRODUTO NO BOLSO (furto/ocultação)
  [2] Gravar 1 clipe de ACAO NORMAL (mão vazia no bolso, item pessoal no bolso, mexer normal)
  [ESPACO] Cancelar o clipe atual caso queira refazer
  [Q / ESC] Salvar dataset .npz e sair
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Set

import cv2
import numpy as np

from src.camera import WebcamStream
from src.detectors.object_tracker import ObjectTracker
from src.detectors.pose_detector import PoseDetector
from src.logic.pocket_predictor import (
    DEFAULT_SEQ_LEN,
    compute_torso_scale,
    extract_frame_pocket_features,
    hand_distance_to_object,
    hand_interacts_with_pocket,
)
from src.utils.drawing import (
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_RED,
    COLOR_YELLOW,
    draw_body_and_pockets,
    draw_footer,
    draw_hud,
    draw_tracked_object,
)

PROJECT_ROOT = Path(__file__).resolve().parent
SEQUENCES_PATH = PROJECT_ROOT / "data" / "raw_sequences" / "pocket_sequences.npz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Coleta de sequencias temporais para PyTorch GRU")
    parser.add_argument(
        "--frames",
        type=int,
        default=DEFAULT_SEQ_LEN,
        help=f"Quantidade de frames por clipe (padrao: {DEFAULT_SEQ_LEN})",
    )
    parser.add_argument(
        "--yolo-backend",
        choices=("world", "yolo11"),
        default="world",
        help="Detector de objetos: 'world' (YOLO-World) ou 'yolo11' (YOLO11s)",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default=None,
        help="Caminho opcional do modelo YOLO",
    )
    parser.add_argument("--yolo-size", type=int, default=None, help="Resolucao YOLO (padrao: 480 world / 640 yolo11)")
    parser.add_argument("--device", type=str, default="auto", help="Dispositivo YOLO: auto, cuda:0 ou cpu")
    parser.add_argument("--yolo-every", type=int, default=None, help="Executa YOLO a cada N frames")
    return parser.parse_args()


def load_existing_sequences(path: Path, expected_seq_len: int) -> tuple[List[np.ndarray], List[int]]:
    if not path.exists():
        return [], []
    data = np.load(path)
    X_arr = data["X"]
    if X_arr.ndim == 3 and X_arr.shape[1] != expected_seq_len:
        print(
            f"[AVISO] Dataset anterior tinha {X_arr.shape[1]} frames/clipe (novo: {expected_seq_len}). "
            "Iniciando novo conjunto com o novo tamanho."
        )
        return [], []
    return [arr for arr in X_arr], [int(v) for v in data["y"]]


def main() -> int:
    args = parse_args()
    seq_len = args.frames
    window_name = f"Coleta de Sequencias Temporais ({seq_len} frames - PyTorch GRU)"
    pose_model = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"

    X_clips, y_labels = load_existing_sequences(SEQUENCES_PATH, expected_seq_len=seq_len)

    recording_label: int | None = None
    current_clip: List[np.ndarray] = []

    print(f"=== COLETA DE SEQUENCIAS TEMPORAIS ({seq_len} FRAMES POR CLIPE) ===")
    print(" DICA: Clique uma vez na janela do video antes de apertar as teclas!")
    print(" [1] Gravar 1 clipe de GUARDANDO PRODUTO NO BOLSO")
    print(" [2] Gravar 1 clipe de ACAO NORMAL (ou item pessoal no bolso)")
    print(" [ESPACO] Cancelar gravacao do clipe atual")
    print(" [Q / ESC] Salvar dataset .npz e encerrar\n")

    yolo_model = args.yolo_model or str(
        PROJECT_ROOT
        / "models"
        / ("yolov8s-worldv2.pt" if args.yolo_backend == "world" else "yolo11s.pt")
    )
    yolo_size = args.yolo_size or (480 if args.yolo_backend == "world" else 640)
    tracker = ObjectTracker(
        model_path=yolo_model,
        backend=args.yolo_backend,
        imgsz=yolo_size,
        device=args.device,
        detect_every=args.yolo_every,
    )
    print(f"Aceleracao YOLO: {tracker.device_label} | Frame skipping: 1/{tracker.detect_every}")
    with (
        PoseDetector(model_path=pose_model) as pose_detector,
        WebcamStream(camera_index=0) as stream,
    ):
        first_frame = True
        while True:
            ok, frame = stream.read()
            if not ok or frame is None:
                break

            body = pose_detector.detect(frame)
            objects = tracker.track(frame)
            feat = extract_frame_pocket_features(body, objects, ignore_personal=True)

            active_pockets: Set[str] = set()
            if body is not None:
                scale = compute_torso_scale(body)
                grab_r = max(60.0, scale * 0.50)
                for obj in objects:
                    holder = None
                    in_pocket = False
                    for h_anc in body.hands:
                        if h_anc.visible and hand_distance_to_object(h_anc, obj) <= grab_r:
                            holder = h_anc.center_px
                    for p in body.pockets:
                        if p.intersects_bbox(obj.bbox, margin=22):
                            in_pocket = True
                            active_pockets.add(p.name)
                    draw_tracked_object(
                        frame, obj, is_held=holder is not None, in_pocket=in_pocket, holder_pt=holder
                    )
                for h_anc in body.hands:
                    if h_anc.visible:
                        for p in body.pockets:
                            if hand_interacts_with_pocket(h_anc, p):
                                active_pockets.add(p.name)
                draw_body_and_pockets(frame, body, active_pockets)

            if recording_label is not None:
                current_clip.append(feat)
                prog = len(current_clip)
                cls_txt = "GUARDANDO NO BOLSO" if recording_label == 1 else "ACAO NORMAL"
                hud_text = f"[REC {prog}/{seq_len}] {cls_txt}!"
                hud_color = COLOR_RED if recording_label == 1 else COLOR_GREEN

                if prog >= seq_len:
                    X_clips.append(np.stack(current_clip, axis=0))
                    y_labels.append(recording_label)
                    current_clip = []
                    recording_label = None
            else:
                n_theft = sum(1 for v in y_labels if v == 1)
                n_norm = sum(1 for v in y_labels if v == 0)
                hud_text = f"PRONTO ({seq_len}f) | Bolso(1): {n_theft} | Normais(2): {n_norm}"
                hud_color = COLOR_CYAN

            draw_hud(frame, fps=stream.fps, status_text=hud_text, status_color=hud_color)
            draw_footer(
                frame,
                f"Clique no video! [1] Bolso ({seq_len}f) | [2] Normal ({seq_len}f) | [ESPACO] Cancelar | [Q] Salvar",
                color=COLOR_YELLOW,
            )

            cv2.imshow(window_name, frame)
            if first_frame:
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                first_frame = False

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord("1") and recording_label is None:
                recording_label = 1
                current_clip = []
            elif key == ord("2") and recording_label is None:
                recording_label = 0
                current_clip = []
            elif key == ord(" ") and recording_label is not None:
                recording_label = None
                current_clip = []

            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    cv2.destroyAllWindows()

    if X_clips:
        SEQUENCES_PATH.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            SEQUENCES_PATH,
            X=np.stack(X_clips, axis=0).astype(np.float32),
            y=np.array(y_labels, dtype=np.int64),
        )
        print(f"\nSalvos {len(X_clips)} clipes temporais ({seq_len} frames cada) em: {SEQUENCES_PATH}")
        print("Para treinar a rede GRU, rode: .\\.venv\\Scripts\\python.exe train_pocket_model.py")
    else:
        print("\nNenhum clipe salvo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
