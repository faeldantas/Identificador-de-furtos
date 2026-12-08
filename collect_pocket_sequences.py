"""Coleta de Clipes Temporais (25 frames por ação) para treinar a Rede Neural PyTorch GRU.

Como funciona:
- Diferente da mão (onde cada frame isolado era uma amostra), aqui cada amostra é um
  CLIPE DE MOVIMENTO de 25 frames consecutivos (~1,5 segundo).
- Pressione [1] e execute o movimento de GUARDAR UM OBJETO NO BOLSO (grava 25 frames).
- Pressione [2] e execute uma ACAO NORMAL (mexer no objeto, pôr mão vazia no bolso, etc.).
- Grave cerca de 15 a 30 clipes de cada classe e pressione [Q] para salvar!
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Set

import cv2
import numpy as np

from src.camera import WebcamStream
from src.detectors.object_tracker import ObjectTracker
from src.detectors.pose_detector import PoseDetector
from src.logic.pocket_predictor import compute_torso_scale, extract_frame_pocket_features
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
SEQ_LEN = 25


def load_existing_sequences(path: Path) -> tuple[List[np.ndarray], List[int]]:
    if not path.exists():
        return [], []
    data = np.load(path)
    X_list = [arr for arr in data["X"]]
    y_list = [int(v) for v in data["y"]]
    return X_list, y_list


def main() -> int:
    window_name = "Coleta de Sequencias Temporais (PyTorch GRU)"
    pose_model = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
    yolo_model = PROJECT_ROOT / "models" / "yolo11n.pt"

    X_clips, y_labels = load_existing_sequences(SEQUENCES_PATH)

    recording_label: int | None = None
    current_clip: List[np.ndarray] = []

    print("=== COLETA DE SEQUENCIAS TEMPORAIS (25 FRAMES POR CLIPE) ===")
    print(" [1] Gravar 1 clipe de GUARDANDO OBJETO NO BOLSO (furto/ocultacao)")
    print(" [2] Gravar 1 clipe de ACAO NORMAL (mao vazia no bolso, segurar objeto normal)")
    print(" [Q / ESC] Salvar dataset .npz e encerrar\n")

    tracker = ObjectTracker(model_path=yolo_model)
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
            feat = extract_frame_pocket_features(body, objects)

            active_pockets: Set[str] = set()
            if body is not None:
                scale = compute_torso_scale(body)
                grab_r = max(55.0, scale * 0.48)
                for h_anc in body.hands:
                    if h_anc.visible:
                        for p in body.pockets:
                            if p.contains_point(h_anc.center_px, margin=14):
                                active_pockets.add(p.name)
                for obj in objects:
                    holder = None
                    for h_anc in body.hands:
                        if h_anc.visible and obj.distance_to_point(h_anc.center_px) <= grab_r:
                            holder = h_anc.center_px
                    draw_tracked_object(frame, obj, is_held=holder is not None, holder_pt=holder)
                draw_body_and_pockets(frame, body, active_pockets)

            if recording_label is not None:
                current_clip.append(feat)
                prog = len(current_clip)
                cls_txt = "GUARDANDO NO BOLSO" if recording_label == 1 else "ACAO NORMAL"
                hud_text = f"[REC {prog}/{SEQ_LEN}] {cls_txt}!"
                hud_color = COLOR_RED if recording_label == 1 else COLOR_GREEN

                if prog >= SEQ_LEN:
                    X_clips.append(np.stack(current_clip, axis=0))
                    y_labels.append(recording_label)
                    current_clip = []
                    recording_label = None
            else:
                n_theft = sum(1 for v in y_labels if v == 1)
                n_norm = sum(1 for v in y_labels if v == 0)
                hud_text = f"PRONTO | Clipes Bolso(1): {n_theft} | Normais(2): {n_norm}"
                hud_color = COLOR_CYAN

            draw_hud(frame, fps=stream.fps, status_text=hud_text, status_color=hud_color)
            draw_footer(
                frame,
                "[1] Gravar clipe GUARDANDO NO BOLSO (25 frames)  |  [2] Gravar clipe NORMAL  |  [Q] Salvar e Sair",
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
        print(f"\nSalvos {len(X_clips)} clipes temporais em: {SEQUENCES_PATH}")
        print("Para treinar a rede GRU, rode: .\\.venv\\Scripts\\python.exe train_pocket_model.py")
    else:
        print("\nNenhum clipe salvo.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
