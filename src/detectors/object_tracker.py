"""Detecção e rastreamento (Object Tracking) de objetos portáteis usando YOLO11s + ByteTrack.

Inclui classificação de itens pessoais (ex.: Celular, Carteira, Chaves) que NÃO devem
gerar alerta de furto em ambiente de supermercado, alertando para qualquer outro objeto.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
from ultralytics import YOLO

# Classes do dataset COCO que podem ser seguradas na mão / colocadas em bolso ou bolsa
# (exclui classe 0 = pessoa, móveis grandes, veículos e eletrodomésticos fixos)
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

# Itens pessoais permitidos no bolso (não disparam alerta de furto em supermercado).
# "Carteira" e "Chaves" já ficam pré-configurados para as próximas fases (YOLO-World / Fine-tuning).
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
    """Executa YOLO11s (640px) com rastreamento ByteTrack mantendo o ID de cada objeto na cena."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11s.pt",
        conf_threshold: float = 0.28,
        imgsz: int = 640,
        only_portable: bool = True,
        personal_labels: Set[str] | None = None,
    ) -> None:
        resolved = Path(model_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        self._model = YOLO(str(resolved))
        self.conf_threshold = conf_threshold
        self.imgsz = imgsz
        self.only_portable = only_portable
        self.personal_labels: Set[str] = (
            set(personal_labels) if personal_labels is not None else set(PERSONAL_ITEM_LABELS)
        )
        self._allowed_classes: List[int] | None = (
            sorted(PORTABLE_COCO_CLASSES.keys()) if only_portable else None
        )

    def track(self, frame_bgr: np.ndarray) -> List[TrackedObject]:
        """Detecta e rastreia objetos no frame atual retornando IDs persistentes."""
        results = self._model.track(
            frame_bgr,
            persist=True,
            tracker="bytetrack.yaml",
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            classes=self._allowed_classes,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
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
            if not self.only_portable and cls_id == 0:
                continue

            x1, y1, x2, y2 = (int(v) for v in xyxy_arr[i])
            label = PORTABLE_COCO_CLASSES.get(
                cls_id, str(names_map.get(cls_id, f"Obj_{cls_id}"))
            )
            is_personal = (cls_id in PERSONAL_COCO_CLASS_IDS) or (
                label in self.personal_labels
            )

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

        return tracked
