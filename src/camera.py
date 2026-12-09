"""Módulo de captura da webcam com leitura assíncrona em thread dedicada e cálculo de FPS."""

from __future__ import annotations

import platform
import threading
import time
from typing import Tuple

import cv2
import numpy as np


class WebcamStream:
    """Gerencia a abertura, leitura assíncrona (multi-thread) e cálculo de FPS da webcam."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        mirror: bool = True,
        threaded: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.target_width = width
        self.target_height = height
        self.mirror = mirror
        self.threaded = threaded

        self._cap: cv2.VideoCapture | None = None
        self._prev_time: float = 0.0
        self.fps: float = 0.0

        self._lock = threading.Lock()
        self._new_frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest_frame: np.ndarray | None = None
        self._stream_ok: bool = False

    def start(self) -> None:
        """Abre a câmera usando DirectShow no Windows e inicia thread de captura contínua."""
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

        if self.threaded:
            ok, first = cap.read()
            if ok and first is not None:
                if self.mirror:
                    first = cv2.flip(first, 1)
                self._latest_frame = first
                self._stream_ok = True
                self._new_frame_event.set()

            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._reader_loop, name="WebcamReaderThread", daemon=True
            )
            self._thread.start()

    def _reader_loop(self) -> None:
        """Lê frames da webcam em segundo plano para nunca bloquear CPU/GPU esperando I/O USB."""
        while not self._stop_event.is_set() and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                with self._lock:
                    self._stream_ok = False
                self._new_frame_event.set()
                break

            if self.mirror:
                frame = cv2.flip(frame, 1)

            with self._lock:
                self._latest_frame = frame
                self._stream_ok = True
            self._new_frame_event.set()

    def _update_fps(self) -> None:
        now = time.perf_counter()
        dt = now - self._prev_time
        self._prev_time = now
        if dt > 0:
            instant_fps = 1.0 / dt
            self.fps = instant_fps if self.fps == 0.0 else (0.9 * self.fps + 0.1 * instant_fps)

    def read(self) -> Tuple[bool, np.ndarray | None]:
        """Retorna o frame mais recente da câmera e atualiza o FPS."""
        if self._cap is None:
            return False, None

        if not self.threaded:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                return False, None
            if self.mirror:
                frame = cv2.flip(frame, 1)
            self._update_fps()
            return True, frame

        # Aguarda o próximo frame novo da câmera sem travar indefinidamente
        self._new_frame_event.wait(timeout=1.0)
        self._new_frame_event.clear()

        with self._lock:
            if not self._stream_ok or self._latest_frame is None:
                return False, None
            frame = self._latest_frame.copy()

        self._update_fps()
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
        """Encerra a thread leitora e libera o dispositivo de vídeo."""
        self._stop_event.set()
        self._new_frame_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "WebcamStream":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
