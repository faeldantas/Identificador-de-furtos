"""Ponto de entrada do Identificador de Furtos (Passo 5 — v2 Supermercado).

Combina:
- MediaPipe Pose (tronco, dedos/mãos e zonas dinâmicas de bolso)
- YOLO11s (640px) + ByteTrack (rastreamento persistente de objetos portáteis)
- Regra de Itens Pessoais (Celular, Carteira, Chaves ignorados; demais objetos monitorados)
- Motor Espaço-Temporal (contato por dedos/caixa + retorno da mão vazia) + PyTorch GRU (60 frames)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Set, Tuple

import cv2

from src.camera import WebcamStream
from src.detectors.hand_detector import HandDetector
from src.detectors.object_tracker import AsyncObjectTracker, ObjectTracker
from src.detectors.pose_detector import (
    PoseDetector,
    enrich_body_with_hand_landmarks,
    should_run_hand_landmarker,
)
from src.logic.hand_ml import HandMLClassifier
from src.logic.hand_state import HandStateResult, HandStateSmoother, classify_hand_landmarks
from src.logic.pocket_gru import PocketGRUInference
from src.logic.pocket_predictor import (
    DEFAULT_SEQ_LEN,
    PocketTheftPredictor,
    compute_torso_scale,
    hand_distance_to_object,
    hand_interacts_with_pocket,
)
from src.utils.drawing import (
    COLOR_MUTED,
    COLOR_PERSONAL,
    COLOR_YELLOW,
    color_for_hand_state,
    color_for_risk,
    draw_body_and_pockets,
    draw_footer,
    draw_hand_overlay,
    draw_hud,
    draw_risk_panel,
    draw_tracked_object,
)

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Identificador de Furtos com Visao Computacional"
    )
    parser.add_argument("--camera", type=int, default=0, help="Indice da webcam (padrao: 0)")
    parser.add_argument("--width", type=int, default=1280, help="Largura alvo do video")
    parser.add_argument("--height", type=int, default=720, help="Altura alvo do video")
    parser.add_argument(
        "--mode",
        choices=("pocket", "hand"),
        default="pocket",
        help="Modo inicial: 'pocket' (Detector de Furto) ou 'hand' (Mao Aberta/Fechada)",
    )
    parser.add_argument(
        "--yolo-backend",
        choices=("world", "yolo11"),
        default="world",
        help="Detector de objetos: 'world' (YOLO-World vocabulario aberto) ou 'yolo11' (YOLO11s COCO)",
    )
    parser.add_argument(
        "--yolo-model",
        type=str,
        default=None,
        help="Caminho opcional dos pesos YOLO (padrao automatico conforme --yolo-backend)",
    )
    parser.add_argument(
        "--yolo-size",
        type=int,
        default=640,
        help="Resolucao YOLO (padrao: 640)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Dispositivo de inferencia YOLO: 'auto' (usa GPU CUDA se disponivel), 'cuda:0' ou 'cpu'",
    )
    parser.add_argument(
        "--yolo-every",
        type=int,
        default=None,
        help="Executa YOLO a cada N frames (padrao: 1 na GPU, 2 na CPU)",
    )
    parser.add_argument(
        "--no-fingers",
        action="store_true",
        help="Desativa os 21 pontos dos dedos (HandLandmarker) dentro do modo de furto",
    )
    parser.add_argument(
        "--sync",
        action="store_true",
        help="Desativa a pipeline multi-thread assincrona (forca modo sequencial)",
    )
    parser.add_argument(
        "--always-fingers",
        action="store_true",
        help="Forca execucao do HandLandmarker em todos os frames (desativa modo inteligente sob demanda)",
    )
    parser.add_argument(
        "--alert-personal",
        action="store_true",
        help="Se ativado, tambem alerta para itens pessoais (Celular/Carteira/Chaves)",
    )
    parser.add_argument(
        "--all-objects",
        action="store_true",
        help="Rastreia todas as classes do COCO (exceto pessoa), nao apenas objetos portateis",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="Desativa o espelhamento horizontal da imagem",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    yolo_model_path = args.yolo_model or str(
        PROJECT_ROOT
        / "models"
        / ("yolov8m-worldv2.pt" if args.yolo_backend == "world" else "yolo11s.pt")
    )
    yolo_size = args.yolo_size
    window_name = f"Identificador de Furtos - Supermercado ({args.yolo_backend.upper()} {yolo_size}px)"

    hand_model_path = PROJECT_ROOT / "models" / "hand_landmarker.task"
    pose_model_path = PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
    ml_hand_path = PROJECT_ROOT / "models" / "hand_classifier.joblib"
    gru_pocket_path = PROJECT_ROOT / "models" / "pocket_gru.pt"

    print(
        f"Carregando modelos (MediaPipe Pose + {Path(yolo_model_path).name} [{args.yolo_backend}] @ {yolo_size}px)..."
    )

    ml_classifier: HandMLClassifier | None = None
    if ml_hand_path.exists():
        ml_classifier = HandMLClassifier(ml_hand_path)

    gru_predictor: PocketGRUInference | None = None
    seq_len = DEFAULT_SEQ_LEN
    if gru_pocket_path.exists():
        gru_predictor = PocketGRUInference(gru_pocket_path)
        seq_len = gru_predictor.seq_len
        print(f"Rede Neural Temporal (PyTorch GRU, {seq_len} frames) carregada.")

    use_ml_hand = ml_classifier is not None
    hand_smoother = HandStateSmoother(window_size=5)
    pocket_predictor = PocketTheftPredictor(
        sequence_len=seq_len,
        ignore_personal=not args.alert_personal,
    )
    current_mode = args.mode

    object_tracker = ObjectTracker(
        model_path=yolo_model_path,
        backend=args.yolo_backend,
        imgsz=yolo_size,
        only_portable=not args.all_objects,
        device=args.device,
        detect_every=args.yolo_every,
    )
    print(
        f"Aceleracao YOLO: {object_tracker.device_label} | "
        f"Arquivo ativo: {object_tracker.active_model_path.name} | "
        f"Frame skipping: 1 a cada {object_tracker.detect_every} frame(s)"
    )

    async_tracker: AsyncObjectTracker | None = (
        None if args.sync else AsyncObjectTracker(object_tracker).start()
    )
    if async_tracker is not None:
        print("Pipeline Assincrona ATIVA (Webcam + CPU MediaPipe + GPU YOLO em threads paralelas).")

    try:
        with (
            PoseDetector(model_path=pose_model_path) as pose_detector,
            HandDetector(model_path=hand_model_path, max_hands=2) as hand_detector,
            WebcamStream(
                camera_index=args.camera,
                width=args.width,
                height=args.height,
                mirror=not args.no_mirror,
                threaded=not args.sync,
            ) as stream,
        ):
            w, h = stream.resolution
            print(
                f"Sistema ativo ({w}x{h})! Itens pessoais (Celular/Carteira/Chaves) sao ignorados; "
                "outros objetos no bolso geram alerta quando a mao retorna vazia."
            )
            first_frame = True
            frame_idx = 0
            cached_hand_states: dict[str, str | None] = {}

            while True:
                ok, frame = stream.read()
                if not ok or frame is None:
                    print("Aviso: falha ao capturar frame da camera.")
                    break
                frame_idx += 1

                if current_mode == "pocket":
                    objects = (
                        async_tracker.track(frame)
                        if async_tracker is not None
                        else object_tracker.track(frame)
                    )
                    body = pose_detector.detect(frame)

                    # Smart HandLandmarker: roda os 21 pontos sob demanda (perto de objeto/bolso/carga)
                    if body is not None and not args.no_fingers:
                        run_hands = args.always_fingers or should_run_hand_landmarker(
                            body=body,
                            objects=objects,
                            has_active_memory=pocket_predictor.has_active_interaction(),
                            frame_idx=frame_idx,
                        )
                        if run_hands:
                            det_hands = hand_detector.detect(frame)
                            hand_smoother.reset_missing(len(det_hands))
                            det_states = []
                            for h_idx, h_obj in enumerate(det_hands):
                                geo_st = classify_hand_landmarks(h_obj.landmarks_px)
                                sm_st = hand_smoother.update(h_idx, geo_st)
                                det_states.append(sm_st.state)
                            enrich_body_with_hand_landmarks(body, det_hands, det_states)
                            for h_anc in body.hands:
                                cached_hand_states[h_anc.name] = h_anc.hand_state
                        else:
                            for h_anc in body.hands:
                                h_anc.hand_state = cached_hand_states.get(h_anc.name)

                    pred = pocket_predictor.update(body, objects)
                    gru_prob = (
                        gru_predictor.predict_proba(pocket_predictor.feature_window)
                        if gru_predictor is not None
                        else None
                    )

                    active_pockets: Set[str] = set()
                    grab_radius = (
                        max(60.0, compute_torso_scale(body) * 0.50)
                        if body is not None
                        else 65.0
                    )

                    for obj in objects:
                        holder_pt: Tuple[int, int] | None = None
                        in_pocket = False
                        if body is not None:
                            best_d = grab_radius
                            for hand in body.hands:
                                if hand.visible:
                                    d = hand_distance_to_object(hand, obj)
                                    if d <= best_d:
                                        best_d = d
                                        holder_pt = hand.center_px
                            for pocket in body.pockets:
                                if pocket.intersects_bbox(obj.bbox, margin=22):
                                    in_pocket = True
                                    active_pockets.add(pocket.name)

                        draw_tracked_object(
                            frame,
                            obj,
                            is_held=holder_pt is not None,
                            in_pocket=in_pocket,
                            holder_pt=holder_pt,
                        )

                    if body is not None:
                        for hand in body.hands:
                            if hand.visible:
                                for pocket in body.pockets:
                                    if hand_interacts_with_pocket(hand, pocket):
                                        active_pockets.add(pocket.name)
                        draw_body_and_pockets(frame, body, active_pockets=active_pockets)

                    effective_risk = (
                        max(pred.risk_score, gru_prob)
                        if gru_prob is not None
                        else pred.risk_score
                    )
                    hud_color = (
                        COLOR_PERSONAL
                        if pred.stage == "ITEM_PESSOAL"
                        else color_for_risk(effective_risk)
                    )
                    draw_hud(
                        frame,
                        fps=stream.fps,
                        status_text=pred.summary_text,
                        status_color=hud_color,
                    )
                    draw_risk_panel(frame, pred, gru_prob=gru_prob)

                    if body is not None and not body.pockets_in_frame:
                        draw_footer(
                            frame,
                            "DICA: Afaste-se ou incline a webcam para mostrar seus bolsos!  |  [R] Resetar  |  [H] Modo Mao",
                            color=COLOR_YELLOW,
                        )
                    else:
                        draw_footer(
                            frame,
                            "Supermercado (YOLO11s 640px): Pessoais ignorados; outros objetos -> alerta ao retornar mao vazia  |  [R] Reset  |  [H] Mao",
                        )

                else:
                    hands = hand_detector.detect(frame)
                    hand_smoother.reset_missing(len(hands))

                    tag = "[ML]" if (use_ml_hand and ml_classifier is not None) else "[GEO]"
                    hud_text = f"{tag} MOSTRE A MAO PARA A CAMERA"
                    hud_color = COLOR_MUTED

                    for idx, hand in enumerate(hands):
                        geo_state = classify_hand_landmarks(hand.landmarks_px)
                        if use_ml_hand and ml_classifier is not None:
                            ml_pred = ml_classifier.predict(hand.landmarks_px)
                            raw_res = HandStateResult(
                                state=ml_pred.state,
                                open_fingers_count=geo_state.open_fingers_count,
                                fingers_open=geo_state.fingers_open,
                            )
                            smoothed = hand_smoother.update(idx, raw_res)
                            box_label = f"[ML] {smoothed.state} ({ml_pred.confidence * 100:.0f}%)"
                        else:
                            smoothed = hand_smoother.update(idx, geo_state)
                            box_label = (
                                f"[GEO] {smoothed.state} ({smoothed.open_fingers_count}/5 dedos)"
                            )

                        draw_hand_overlay(frame, hand, smoothed, custom_label=box_label)
                        if idx == 0:
                            hud_text = box_label
                            hud_color = color_for_hand_state(smoothed.state)

                    draw_hud(frame, fps=stream.fps, status_text=hud_text, status_color=hud_color)
                    draw_footer(
                        frame,
                        "Modo Mao (Passos 2/3)  |  [M] Alternar ML/GEO  |  [H] Voltar ao Detector de Furto",
                    )

                cv2.imshow(window_name, frame)
                if first_frame:
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 1)
                    cv2.setWindowProperty(window_name, cv2.WND_PROP_TOPMOST, 0)
                    first_frame = False

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    break
                elif key in (ord("r"), ord("R")):
                    pocket_predictor.reset()
                elif key in (ord("h"), ord("H")):
                    current_mode = "hand" if current_mode == "pocket" else "pocket"
                    hand_smoother.reset_missing(0)
                elif (
                    current_mode == "hand"
                    and key in (ord("m"), ord("M"))
                    and ml_classifier is not None
                ):
                    use_ml_hand = not use_ml_hand
                    hand_smoother.reset_missing(0)

                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
    except RuntimeError as err:
        print(f"\n[ERRO] {err}", file=sys.stderr)
        return 1
    finally:
        if async_tracker is not None:
            async_tracker.close()
        cv2.destroyAllWindows()

    print("Aplicacao encerrada.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
