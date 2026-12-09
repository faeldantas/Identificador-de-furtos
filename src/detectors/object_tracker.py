"""Detecção e rastreamento (Object Tracking) de objetos portáteis usando YOLO11s ou YOLO-World + ByteTrack.

Suporta dois backends:
- "world" (YOLO-World v2): vocabulário aberto por texto livre (reconhece carteira, chaves,
  celular e produtos de supermercado sem precisar retreinar o modelo).
- "yolo11" (YOLO11s): 80 classes fixas do COCO, mais leve na CPU.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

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


class ObjectTracker:
    """Executa YOLO11s ou YOLO-World com rastreamento ByteTrack mantendo o ID de cada objeto."""

    def __init__(
        self,
        model_path: str | Path = "models/yolov8s-worldv2.pt",
        backend: str = "world",
        conf_threshold: float = 0.25,
        imgsz: int = 480,
        only_portable: bool = True,
        personal_labels: Set[str] | None = None,
        world_prompts: Dict[str, str] | None = None,
        device: str = "auto",
        detect_every: int | None = None,
    ) -> None:
        self.backend = backend
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.only_portable = only_portable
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

        resolved = Path(model_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)

        if backend == "world":
            self._model = YOLOWorld(str(resolved))
            self._prompt_list = list(self.world_prompts.keys())
            self._model.set_classes(self._prompt_list)
            self._allowed_classes: List[int] | None = None
        else:
            self._model = YOLO(str(resolved))
            self._prompt_list = []
            self._allowed_classes = (
                sorted(PORTABLE_COCO_CLASSES.keys()) if only_portable else None
            )

    def track(self, frame_bgr: np.ndarray) -> List[TrackedObject]:
        """Detecta e rastreia objetos no frame atual retornando IDs persistentes."""
        self._frame_counter += 1
        if self.detect_every > 1 and (self._frame_counter % self.detect_every != 1) and self._last_tracked:
            return list(self._last_tracked)

        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            classes=self._allowed_classes,
            device=self.device,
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

        for i in range(len(xyxy_arr)):
            cls_id = int(cls_arr[i])

            if self.backend == "world":
                prompt = (
                    self._prompt_list[cls_id]
                    if 0 <= cls_id < len(self._prompt_list)
                    else str(names_map.get(cls_id, f"Obj_{cls_id}"))
                )
                label = self.world_prompts.get(prompt, prompt)
                is_personal = label in self.personal_labels
            else:
                if not self.only_portable and cls_id == 0:
                    continue
                label = PORTABLE_COCO_CLASSES.get(
                    cls_id, str(names_map.get(cls_id, f"Obj_{cls_id}"))
                )
                is_personal = (cls_id in PERSONAL_COCO_CLASS_IDS) or (
                    label in self.personal_labels
                )

            x1, y1, x2, y2 = (int(v) for v in xyxy_arr[i])
            tracked.append(
                TrackedObject(
                    track_id=int(id_arr[i]),
                    class_id=cls_id,
                    label=label,
                    confidence=float(conf_arr[i]),
                    bbox=(x1, y1, x2, y2),
                    is_personal=is_personal,
                )
            )

        self._last_tracked = tracked
        return tracked
