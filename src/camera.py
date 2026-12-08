"""Módulo de captura da webcam com cálculo suavizado de FPS."""

from __future__ import annotations

import platform
import time
from typing import Tuple

import cv2
import numpy as np


class WebcamStream:
    """Gerencia a abertura, leitura de frames e cálculo de FPS da webcam."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        mirror: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.target_width = width
        self.target_height = height
        self.mirror = mirror

        self._cap: cv2.VideoCapture | None = None
        self._prev_time: float = 0.0
        self.fps: float = 0.0

    def start(self) -> None:
        """Abre a câmera usando DirectShow no Windows para inicialização rápida."""
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index)

        if not cap.isOpened():
            raise RuntimeError(
                f"Não foi possível abrir a câmera no índice {self.camera_index}. "
                "Verifique se a webcam está conectada ou tente --camera 1."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)

        self._cap = cap
        self._prev_time = time.perf_counter()

    def read(self) -> Tuple[bool, np.ndarray | None]:
        """Lê um frame da webcam, aplica espelhamento opcional e atualiza o FPS."""
        if self._cap is None:
            return False, None

        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False, None

        if self.mirror:
            frame = cv2.flip(frame, 1)

        now = time.perf_counter()
        dt = now - self._prev_time
        self._prev_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            # Média móvel exponencial para evitar oscilação brusca na tela
            self.fps = instant_fps if self.fps == 0.0 else (0.9 * self.fps + 0.1 * instant_fps)

        return True, frame

    @property
    def resolution(self) -> Tuple[int, int]:
        """Retorna (largura, altura) reais negociadas com a webcam."""
        if self._cap is None:
            return (0, 0)
        w = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return (w, h)

    def release(self) -> None:
        """Libera o dispositivo de vídeo."""
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "WebcamStream":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
