"""Detecção e rastreamento (Object Tracking) de objetos portáteis usando YOLO11s ou YOLO-World + ByteTrack.

Suporta dois backends:
- "world" (YOLO-World v2): vocabulário aberto por texto livre (reconhece carteira, chaves,
  celular e produtos de supermercado sem precisar retreinar o modelo).
- "yolo11" (YOLO11s): 80 classes fixas do COCO, mais leve na CPU.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
import threading
import time
from typing import Deque, Dict, List, Set, Tuple

import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld

# Classes do dataset COCO que podem ser seguradas na mão / colocadas em bolso ou bolsa
PORTABLE_COCO_CLASSES: Dict[int, str] = {
    24: "Mochila",
    25: "Guarda-chuva",
    26: "Bolsa",
    27: "Gravata",
    32: "Bola",
    39: "Garrafa",
    40: "Taca",
    41: "Copo",
    42: "Garfo",
    43: "Faca",
    44: "Colher",
    45: "Tigela",
    46: "Banana",
    47: "Maca",
    48: "Sanduiche",
    49: "Laranja",
    54: "Rosquinha",
    55: "Bolo",
    64: "Mouse",
    65: "Controle",
    66: "Teclado",
    67: "Celular",
    73: "Livro",
    74: "Relogio",
    75: "Vaso",
    76: "Tesoura",
    77: "Pelucia",
    78: "Secador",
    79: "Escova",
}

# Vocabulário aberto para o YOLO-World: mapeia prompt em inglês -> rótulo em português
WORLD_PROMPT_TO_LABEL: Dict[str, str] = {
    # Itens pessoais (ignorados no alerta de furto)
    "cell phone": "Celular",
    "wallet": "Carteira",
    "keys": "Chaves",
    # Produtos / embalagens comuns de supermercado e objetos portáteis
    "bottle": "Garrafa",
    "soda can": "Lata",
    "snack bag": "Salgadinho",
    "chocolate bar": "Chocolate",
    "box": "Caixa",
    "package": "Embalagem",
    "cup": "Copo",
    "glasses": "Oculos",
    "headphones": "Fones",
    "watch": "Relogio",
    "pen": "Caneta",
    "book": "Livro",
    "scissors": "Tesoura",
    "remote control": "Controle",
    "computer mouse": "Mouse",
}

# Itens pessoais permitidos no bolso (não disparam alerta de furto em supermercado).
PERSONAL_ITEM_LABELS: Set[str] = {"Celular", "Carteira", "Chaves"}
PERSONAL_COCO_CLASS_IDS: Set[int] = {67}  # 67 = cell phone no COCO


@dataclass
class TrackedObject:
    """Representa um objeto detectado e rastreado com ID persistente entre frames."""

    track_id: int
    class_id: int
    label: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    is_personal: bool = False

    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    def distance_to_point(self, pt: Tuple[int, int]) -> float:
        """Distância mínima (0 se estiver dentro) entre um ponto (x, y) e a caixa do objeto."""
        px, py = pt
        x1, y1, x2, y2 = self.bbox
        dx = max(x1 - px, 0, px - x2)
        dy = max(y1 - py, 0, py - y2)
        return float(np.hypot(dx, dy))


class TrackClassSmoother:
    """Estabiliza o rótulo de cada track_id via votação ponderada por confiança nos últimos N frames.

    Evita que um produto (ex.: Garrafa/Caixa) pisque como 'Celular' por 1 frame ruidoso
    e acabe ignorado indevidamente como item pessoal.
    """

    def __init__(self, window_size: int = 12, max_stale_frames: int = 90) -> None:
        self.window_size = window_size
        self.max_stale_frames = max_stale_frames
        self._history: Dict[int, Deque[Tuple[int, str, float]]] = {}
        self._last_seen_frame: Dict[int, int] = {}

    def smooth(
        self, track_id: int, class_id: int, label: str, confidence: float, frame_idx: int
    ) -> Tuple[int, str]:
        if track_id not in self._history:
            self._history[track_id] = deque(maxlen=self.window_size)
        self._history[track_id].append((class_id, label, confidence))
        self._last_seen_frame[track_id] = frame_idx

        scores: Dict[Tuple[int, str], float] = defaultdict(float)
        for cid, lbl, conf in self._history[track_id]:
            scores[(cid, lbl)] += conf

        best_cid, best_label = max(scores.items(), key=lambda kv: kv[1])[0]
        return best_cid, best_label

    def prune(self, current_frame: int) -> None:
        stale = [
            tid
            for tid, last_f in self._last_seen_frame.items()
            if (current_frame - last_f) > self.max_stale_frames
        ]
        for tid in stale:
            self._history.pop(tid, None)
            self._last_seen_frame.pop(tid, None)


class ObjectTracker:
    """Executa YOLO11s ou YOLO-World com rastreamento ByteTrack mantendo o ID de cada objeto."""

    def __init__(
        self,
        model_path: str | Path = "models/yolov8m-worldv2.pt",
        backend: str = "world",
        conf_threshold: float = 0.32,
        imgsz: int = 640,
        only_portable: bool = True,
        personal_labels: Set[str] | None = None,
        world_prompts: Dict[str, str] | None = None,
        device: str = "auto",
        detect_every: int | None = None,
        min_box_px: int = 20,
        max_area_ratio: float = 0.45,
    ) -> None:
        self.backend = backend
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.only_portable = only_portable
        self.min_box_px = min_box_px
        self.max_area_ratio = max_area_ratio
        self.personal_labels: Set[str] = (
            set(personal_labels) if personal_labels is not None else set(PERSONAL_ITEM_LABELS)
        )
        self.world_prompts = (
            dict(world_prompts) if world_prompts is not None else dict(WORLD_PROMPT_TO_LABEL)
        )

        # Seleção automática de GPU NVIDIA (CUDA) quando disponível
        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        if self.device.startswith("cuda") and torch.cuda.is_available():
            self.device_label = f"GPU ({torch.cuda.get_device_name(0)})"
        else:
            self.device = "cpu"
            self.device_label = "CPU"

        # Frame skipping controlado: 1 (todos os frames) na GPU, 2 na CPU para manter FPS fluido
        self.detect_every = max(
            1,
            int(detect_every) if detect_every is not None else (1 if self.device.startswith("cuda") else 2),
        )
        self._frame_counter = 0
        self._last_tracked: List[TrackedObject] = []
        self._class_smoother = TrackClassSmoother(window_size=12, max_stale_frames=90)

        resolved = Path(model_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self._prompt_list = list(self.world_prompts.keys()) if backend == "world" else []

        # Se estiver na GPU CUDA e já existir um motor TensorRT (.engine) compilado (ou -baked.pt sem CLIP), usa-o
        if resolved.suffix.lower() == ".pt" and not resolved.stem.endswith("-baked"):
            baked_engine = resolved.with_name(f"{resolved.stem}-baked.engine")
            direct_engine = resolved.with_suffix(".engine")
            baked_pt = resolved.with_name(f"{resolved.stem}-baked.pt")
            if self.device.startswith("cuda") and baked_engine.exists():
                resolved = baked_engine
            elif self.device.startswith("cuda") and direct_engine.exists():
                resolved = direct_engine
            elif backend == "world" and baked_pt.exists():
                resolved = baked_pt

        self.active_model_path = resolved
        is_compiled_graph = resolved.suffix.lower() in {".engine", ".onnx", ".torchscript"}

        if is_compiled_graph:
            # Modelos compilados (.engine TensorRT / .onnx) já possuem as classes congeladas no grafo
            self._model = YOLO(str(resolved), task="detect")
            self._allowed_classes = (
                None
                if backend == "world"
                else (sorted(PORTABLE_COCO_CLASSES.keys()) if only_portable else None)
            )
        elif backend == "world":
            self._model = YOLOWorld(str(resolved))
            # Se for o modelo -baked.pt já salvo com as 18 classes, evita recarregar o CLIP de 338 MB
            if not resolved.stem.endswith("-baked"):
                self._model.set_classes(self._prompt_list)
            self._allowed_classes = None
        else:
            self._model = YOLO(str(resolved))
            self._allowed_classes = (
                sorted(PORTABLE_COCO_CLASSES.keys()) if only_portable else None
            )

    def track(self, frame_bgr: np.ndarray) -> List[TrackedObject]:
        """Detecta e rastreia objetos no frame atual retornando IDs persistentes."""
        self._frame_counter += 1
        if self.detect_every > 1 and (self._frame_counter % self.detect_every != 1) and self._last_tracked:
            return list(self._last_tracked)

        self._use_half = self.device.startswith("cuda") and torch.cuda.is_available()
        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            classes=self._allowed_classes,
            device=self.device,
            half=self._use_half,
            verbose=False,
        )
        if not results:
            self._last_tracked = []
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            self._last_tracked = []
            return []

        xyxy_arr = boxes.xyxy.cpu().numpy().astype(np.int32)
        cls_arr = boxes.cls.cpu().numpy().astype(np.int32)
        conf_arr = boxes.conf.cpu().numpy().astype(np.float32)

        if boxes.id is not None:
            id_arr = boxes.id.cpu().numpy().astype(np.int32)
        else:
            id_arr = np.arange(1, len(xyxy_arr) + 1, dtype=np.int32)

        tracked: List[TrackedObject] = []
        names_map = results[0].names or {}

        fh, fw = frame_bgr.shape[:2]
        frame_area = max(1, fh * fw)

        for i in range(len(xyxy_arr)):
            x1, y1, x2, y2 = (int(v) for v in xyxy_arr[i])
            bw, bh = max(0, x2 - x1), max(0, y2 - y1)
            if bw < self.min_box_px or bh < self.min_box_px:
                continue
            if (bw * bh) / frame_area > self.max_area_ratio:
                continue

            cls_id = int(cls_arr[i])
            track_id = int(id_arr[i])
            conf = float(conf_arr[i])

            if self.backend == "world":
                prompt = (
                    self._prompt_list[cls_id]
                    if 0 <= cls_id < len(self._prompt_list)
                    else str(names_map.get(cls_id, f"Obj_{cls_id}"))
                )
                raw_label = self.world_prompts.get(prompt, prompt)
            else:
                if not self.only_portable and cls_id == 0:
                    continue
                raw_label = PORTABLE_COCO_CLASSES.get(
                    cls_id, str(names_map.get(cls_id, f"Obj_{cls_id}"))
                )

            stable_cls_id, stable_label = self._class_smoother.smooth(
                track_id=track_id,
                class_id=cls_id,
                label=raw_label,
                confidence=conf,
                frame_idx=self._frame_counter,
            )

            if self.backend == "world":
                is_personal = stable_label in self.personal_labels
            else:
                is_personal = (stable_cls_id in PERSONAL_COCO_CLASS_IDS) or (
                    stable_label in self.personal_labels
                )

            tracked.append(
                TrackedObject(
                    track_id=track_id,
                    class_id=stable_cls_id,
                    label=stable_label,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    is_personal=is_personal,
                )
            )

        self._class_smoother.prune(self._frame_counter)
        self._last_tracked = tracked
        return tracked


class AsyncObjectTracker:
    """Executa o ObjectTracker (GPU YOLO) em thread paralela ao MediaPipe (CPU).

    Permite que a captura de vídeo, o MediaPipe Pose/Hands na CPU e a renderização na tela
    rodem na taxa máxima da webcam (~30 FPS) sem ficarem bloqueados esperando a GPU terminar.
    """

    def __init__(self, tracker: ObjectTracker) -> None:
        self.tracker = tracker
        self._lock = threading.Lock()
        self._work_event = threading.Event()
        self._stop_event = threading.Event()
        self._pending_frame: np.ndarray | None = None
        self._latest_results: List[TrackedObject] = []
        self.yolo_fps: float = 0.0
        self._thread: threading.Thread | None = None

    def start(self) -> "AsyncObjectTracker":
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker_loop, name="AsyncYOLOWorker", daemon=True
        )
        self._thread.start()
        return self

    def _worker_loop(self) -> None:
        prev = time.perf_counter()
        while not self._stop_event.is_set():
            self._work_event.wait(timeout=0.5)
            self._work_event.clear()
            if self._stop_event.is_set():
                break

            with self._lock:
                frame = self._pending_frame
                self._pending_frame = None

            if frame is None:
                continue

            results = self.tracker.track(frame)
            now = time.perf_counter()
            dt = now - prev
            prev = now
            if dt > 0:
                inst = 1.0 / dt
                self.yolo_fps = inst if self.yolo_fps == 0.0 else (0.85 * self.yolo_fps + 0.15 * inst)

            with self._lock:
                self._latest_results = results

    def track(self, frame_bgr: np.ndarray) -> List[TrackedObject]:
        """Envia o frame atual para a GPU sem bloquear e devolve a detecção mais recente."""
        with self._lock:
            self._pending_frame = frame_bgr.copy()
            current = list(self._latest_results)
        self._work_event.set()
        return current

    def close(self) -> None:
        self._stop_event.set()
        self._work_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None

    def __enter__(self) -> "AsyncObjectTracker":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
