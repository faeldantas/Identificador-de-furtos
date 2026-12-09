"""Detector de Pose Corporal (33 pontos) e mapeamento dinâmico das Zonas de Bolso."""

from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)

# Conexões principais do tronco e braços para visualização limpa
UPPER_BODY_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (11, 12),  # Ombros
    (11, 23), (12, 24),  # Tronco lateral
    (23, 24),  # Quadril
    (11, 13), (13, 15),  # Braço 1
    (12, 14), (14, 16),  # Braço 2
    (23, 25), (24, 26),  # Coxas superiores
)


@dataclass
class PocketZone:
    """Região retangular estimada de um bolso no frame."""

    name: str  # "BOLSO ESQ" ou "BOLSO DIR" (referente à tela)
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)

    def contains_point(self, pt: Tuple[int, int], margin: int = 0) -> bool:
        x, y = pt
        x1, y1, x2, y2 = self.bbox
        return (x1 - margin) <= x <= (x2 + margin) and (y1 - margin) <= y <= (y2 + margin)

    def intersects_bbox(self, other: Tuple[int, int, int, int], margin: int = 0) -> bool:
        """Retorna True se a caixa de um objeto tocar ou sobrepor a zona do bolso."""
        ox1, oy1, ox2, oy2 = other
        x1, y1, x2, y2 = self.bbox
        return not (
            ox2 < (x1 - margin)
            or ox1 > (x2 + margin)
            or oy2 < (y1 - margin)
            or oy1 > (y2 + margin)
        )

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)


@dataclass
class HandAnchor:
    """Posição estimada da palma, pulso e pontas dos dedos a partir da Pose corporal."""

    name: str  # "MAO ESQ" ou "MAO DIR" (referente à tela)
    center_px: Tuple[int, int]
    wrist_px: Tuple[int, int]
    visible: bool
    finger_pts: Tuple[Tuple[int, int], ...] = ()

    @property
    def all_points(self) -> Tuple[Tuple[int, int], ...]:
        """Todos os pontos disponíveis da mão (palma, pulso e dedos) para checar contato."""
        return (self.center_px, self.wrist_px) + self.finger_pts


@dataclass
class DetectedBody:
    """Representa o corpo rastreado, posição das duas mãos e zonas dos bolsos."""

    landmarks_px: np.ndarray   # Shape (33, 2) em pixels (sem clip para checar bordas)
    visibility: np.ndarray     # Shape (33,) em [0..1]
    hands: List[HandAnchor]    # Mãos visíveis
    pockets: List[PocketZone]  # Zonas de bolso (esquerdo e direito da tela)
    pockets_in_frame: bool     # True se a região do quadril estiver dentro do vídeo


def ensure_pose_model(model_path: Path) -> Path:
    """Baixa o modelo pose_landmarker_lite.task caso ainda não exista."""
    if not model_path.exists() or model_path.stat().st_size < 100_000:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Baixando modelo MediaPipe PoseLandmarker para {model_path}...")
        urllib.request.urlretrieve(POSE_MODEL_URL, model_path)
        print("Download concluido.")
    return model_path


class PoseDetector:
    """Rastreia tronco, braços, mãos e calcula dinamicamente a região dos bolsos."""

    def __init__(
        self,
        model_path: str | Path = "models/pose_landmarker_lite.task",
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        resolved = ensure_pose_model(Path(model_path))
        model_bytes = resolved.read_bytes()

        base_options = mp_python.BaseOptions(model_asset_buffer=model_bytes)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_pose_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._t0 = time.perf_counter()
        self._last_ts_ms = 0

    def detect(self, frame_bgr: np.ndarray) -> DetectedBody | None:
        """Detecta a pessoa principal e calcula âncoras de mãos e zonas de bolso."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int((time.perf_counter() - self._t0) * 1000)
        ts_ms = max(self._last_ts_ms + 1, now_ms)
        self._last_ts_ms = ts_ms

        result = self._landmarker.detect_for_video(mp_image, ts_ms)
        if not result.pose_landmarks:
            return None

        lm_list = result.pose_landmarks[0]
        pts_px = np.array([[lm.x * w, lm.y * h] for lm in lm_list], dtype=np.float32)
        vis = np.array(
            [float(lm.visibility) if lm.visibility is not None else 1.0 for lm in lm_list],
            dtype=np.float32,
        )

        # Escala anatômica do tronco (distância entre quadris ou ombros)
        hip_dist = float(np.linalg.norm(pts_px[23] - pts_px[24]))
        shoulder_dist = float(np.linalg.norm(pts_px[11] - pts_px[12]))
        torso_scale = max(hip_dist, shoulder_dist * 0.68, 80.0)

        # Verifica se o quadril está visível dentro da altura do frame da webcam
        hips_y_min = float(min(pts_px[23, 1], pts_px[24, 1]))
        pockets_in_frame = hips_y_min < (h * 0.95) and max(vis[23], vis[24]) >= 0.20

        # Calcula os dois bolsos ordenados pela posição X na tela (esquerda / direita)
        hip_pair = sorted([pts_px[23], pts_px[24]], key=lambda p: float(p[0]))
        mid_x = 0.5 * float(hip_pair[0][0] + hip_pair[1][0])

        pockets: List[PocketZone] = []
        box_w = int(torso_scale * 0.64)
        box_h = int(torso_scale * 0.80)

        for idx, hip_pt in enumerate(hip_pair):
            hx, hy = float(hip_pt[0]), float(hip_pt[1])
            # Desloca levemente para a borda externa do quadril (onde ficam bolsos laterais/frontais)
            outward = -0.10 * torso_scale if hx < mid_x else 0.10 * torso_scale
            cx = int(hx + outward)
            cy = int(hy + 0.12 * torso_scale)

            x1 = int(np.clip(cx - box_w // 2, 0, w - 1))
            y1 = int(np.clip(cy - box_h // 2, 0, h - 1))
            x2 = int(np.clip(cx + box_w // 2, 0, w - 1))
            y2 = int(np.clip(cy + box_h // 2, 0, h - 1))

            name = "BOLSO ESQ" if idx == 0 else "BOLSO DIR"
            pockets.append(PocketZone(name=name, bbox=(x1, y1, x2, y2)))

        # Calcula palma, pulso e pontos dos dedos (indicador, mínimo, polegar) das duas mãos
        raw_hands = [
            (15, 19, 17, 21),  # Braço A (pulso 15, indicador 19, mínimo 17, polegar 21)
            (16, 20, 18, 22),  # Braço B (pulso 16, indicador 20, mínimo 18, polegar 22)
        ]
        hand_items = []
        for w_idx, i_idx, p_idx, t_idx in raw_hands:
            palm_xy = (pts_px[w_idx] * 0.35 + pts_px[i_idx] * 0.35 + pts_px[p_idx] * 0.30)
            cx = int(np.clip(palm_xy[0], 0, w - 1))
            cy = int(np.clip(palm_xy[1], 0, h - 1))
            wx = int(np.clip(pts_px[w_idx, 0], 0, w - 1))
            wy = int(np.clip(pts_px[w_idx, 1], 0, h - 1))
            f_pts = tuple(
                (
                    int(np.clip(pts_px[k, 0], 0, w - 1)),
                    int(np.clip(pts_px[k, 1], 0, h - 1)),
                )
                for k in (i_idx, p_idx, t_idx)
            )
            is_vis = bool(
                vis[w_idx] >= 0.30
                and 0 <= pts_px[w_idx, 0] <= w
                and 0 <= pts_px[w_idx, 1] <= h
            )
            hand_items.append((cx, cy, wx, wy, is_vis, f_pts))

        # Ordena pelo X na tela para nomear MAO ESQ / MAO DIR de forma consistente com o espelho
        hand_items.sort(key=lambda item: item[0])
        hands = [
            HandAnchor(
                name="MAO ESQ" if idx == 0 else "MAO DIR",
                center_px=(cx, cy),
                wrist_px=(wx, wy),
                visible=is_vis,
                finger_pts=f_pts,
            )
            for idx, (cx, cy, wx, wy, is_vis, f_pts) in enumerate(hand_items)
        ]

        return DetectedBody(
            landmarks_px=pts_px,
            visibility=vis,
            hands=hands,
            pockets=pockets,
            pockets_in_frame=pockets_in_frame,
        )

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()

    def __enter__(self) -> "PoseDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
