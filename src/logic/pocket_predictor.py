"""Motor espaço-temporal para prever ocultação de objetos no bolso (Passo 5).

Rastreia a sequência de eventos no tempo real (em segundos, independente do FPS):
1. Objeto detectado próximo/na mão (SEGURANDO).
2. Mão carregando o objeto aproxima-se e entra na Zona do Bolso (NO_BOLSO).
3. Objeto sofre oclusão (desaparece da visão do YOLO dentro/perto do bolso).
4. Mão sai do bolso vazia (ou permanece ocultando o objeto lá dentro) -> ALERTA_FURTO!

Inclui proteção contra falsos positivos:
- Mão vazia entrando no bolso -> risco baixo (12%), sem alerta.
- Objeto deixado na mesa antes de colocar a mão no bolso -> cancela memória de carga.
- Objeto retirado de volta na mão logo ao sair do bolso -> cancela alerta.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from src.detectors.object_tracker import TrackedObject
from src.detectors.pose_detector import DetectedBody, PocketZone

NUM_TEMPORAL_FEATURES = 10


@dataclass
class CarriedItemMemory:
    """Memória temporal de um objeto visto recentemente em uma das mãos."""

    track_id: int
    class_id: int
    label: str
    last_seen_time: float
    last_seen_pos: Tuple[int, int]
    frames_held: int = 1


@dataclass
class HandPocketTracker:
    """Estado temporal individual de cada mão (MAO ESQ / MAO DIR)."""

    carrying: Optional[CarriedItemMemory] = None
    entered_pocket_name: Optional[str] = None
    entered_pocket_time: Optional[float] = None
    exited_pocket_time: Optional[float] = None
    pending_verification_pocket: Optional[str] = None
    pending_item: Optional[CarriedItemMemory] = None


@dataclass
class TheftEvent:
    """Registro de um evento confirmado de ocultação de objeto no bolso."""

    timestamp: float
    hand_name: str
    pocket_name: str
    object_label: str
    confidence: float


@dataclass
class PocketPredictionOutput:
    """Saída consolidada frame a frame para exibição e tomada de decisão."""

    risk_score: float               # 0.0 a 1.0 (0% a 100%)
    stage: str                      # "NORMAL", "SEGURANDO", "NO_BOLSO", "VERIFICANDO", "ALERTA_FURTO"
    summary_text: str               # Texto curto para o HUD
    alert_active: bool              # True enquanto o banner vermelho de furto estiver ativo
    latest_event: Optional[TheftEvent]
    total_events: int
    feature_vector: np.ndarray      # Vetor 1D (10 features) deste frame para o modelo PyTorch GRU


def compute_torso_scale(body: DetectedBody) -> float:
    pts = body.landmarks_px
    return max(
        float(np.linalg.norm(pts[23] - pts[24])),
        float(np.linalg.norm(pts[11] - pts[12])) * 0.68,
        80.0,
    )


def extract_frame_pocket_features(
    body: Optional[DetectedBody],
    objects: List[TrackedObject],
) -> np.ndarray:
    """Extrai 10 features normalizadas do frame atual para sequências temporais (PyTorch GRU)."""
    if body is None or not body.pockets:
        return np.array(
            [3.0, 0.0, 3.0, 0.0, 3.0, float(bool(objects)), 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    scale = compute_torso_scale(body)
    min_hand_pocket = 3.0
    hand_in_pocket = 0.0
    for hand in body.hands:
        if not hand.visible:
            continue
        for pocket in body.pockets:
            d = (
                float(
                    np.hypot(
                        hand.center_px[0] - pocket.center[0],
                        hand.center_px[1] - pocket.center[1],
                    )
                )
                / scale
            )
            min_hand_pocket = min(min_hand_pocket, d)
            if pocket.contains_point(hand.center_px, margin=14):
                hand_in_pocket = 1.0

    min_hand_obj = 3.0
    obj_held = 0.0
    min_obj_pocket = 3.0
    grab_radius = max(55.0, scale * 0.48)

    for obj in objects:
        for hand in body.hands:
            if not hand.visible:
                continue
            d_px = obj.distance_to_point(hand.center_px)
            min_hand_obj = min(min_hand_obj, d_px / scale)
            if d_px <= grab_radius:
                obj_held = 1.0
        for pocket in body.pockets:
            d_op = (
                float(
                    np.hypot(
                        obj.center[0] - pocket.center[0],
                        obj.center[1] - pocket.center[1],
                    )
                )
                / scale
            )
            min_obj_pocket = min(min_obj_pocket, d_op)

    rel_coords = [0.0, 0.0, 0.0, 0.0]
    for idx in range(min(2, len(body.hands), len(body.pockets))):
        h_anc = body.hands[idx]
        p_zone = body.pockets[idx]
        if h_anc.visible:
            rel_coords[idx * 2] = float(
                np.clip((h_anc.center_px[0] - p_zone.center[0]) / scale, -3.0, 3.0)
            )
            rel_coords[idx * 2 + 1] = float(
                np.clip((h_anc.center_px[1] - p_zone.center[1]) / scale, -3.0, 3.0)
            )

    return np.array(
        [
            float(np.clip(min_hand_pocket, 0.0, 3.0)),
            hand_in_pocket,
            float(np.clip(min_hand_obj, 0.0, 3.0)),
            obj_held,
            float(np.clip(min_obj_pocket, 0.0, 3.0)),
            1.0 if objects else 0.0,
            *rel_coords,
        ],
        dtype=np.float32,
    )


class PocketTheftPredictor:
    """Analisa a dinâmica temporal entre mãos, objetos rastreados e bolsos."""

    def __init__(
        self,
        carry_memory_sec: float = 2.4,
        exit_verify_sec: float = 0.32,
        conceal_dwell_sec: float = 1.15,
        alert_hold_sec: float = 4.5,
        sequence_len: int = 25,
    ) -> None:
        self.carry_memory_sec = carry_memory_sec
        self.exit_verify_sec = exit_verify_sec
        self.conceal_dwell_sec = conceal_dwell_sec
        self.alert_hold_sec = alert_hold_sec
        self.sequence_len = sequence_len

        self._hand_states: Dict[str, HandPocketTracker] = {
            "MAO ESQ": HandPocketTracker(),
            "MAO DIR": HandPocketTracker(),
        }
        self.events: List[TheftEvent] = []
        self._last_alert_time: float = -999.0
        self.feature_window: Deque[np.ndarray] = deque(maxlen=sequence_len)

    def reset(self) -> None:
        """Limpa alertas e memórias temporais (tecla [R])."""
        for k in list(self._hand_states.keys()):
            self._hand_states[k] = HandPocketTracker()
        self.events.clear()
        self._last_alert_time = -999.0
        self.feature_window.clear()

    def _register_theft_event(
        self, now: float, hand_name: str, pocket_name: str, item: CarriedItemMemory, conf: float
    ) -> None:
        evt = TheftEvent(
            timestamp=now,
            hand_name=hand_name,
            pocket_name=pocket_name,
            object_label=item.label,
            confidence=conf,
        )
        self.events.append(evt)
        self._last_alert_time = now

    def _is_item_visible_outside_pockets(
        self,
        item: CarriedItemMemory,
        hand_pt: Tuple[int, int],
        pockets: List[PocketZone],
        objects: List[TrackedObject],
        grab_radius: float,
    ) -> bool:
        """Retorna True se o objeto tiver sido deixado visível fora do bolso e longe da mão."""
        for obj in objects:
            same_item = obj.track_id == item.track_id or obj.class_id == item.class_id
            if not same_item:
                continue
            in_any_pocket = any(p.contains_point(obj.center, margin=25) for p in pockets)
            near_this_hand = obj.distance_to_point(hand_pt) <= (grab_radius * 1.25)
            if not in_any_pocket and not near_this_hand:
                return True
        return False

    def update(
        self,
        body: Optional[DetectedBody],
        objects: List[TrackedObject],
        now: Optional[float] = None,
    ) -> PocketPredictionOutput:
        """Atualiza a máquina de estados temporal com as detecções do frame atual."""
        if now is None:
            now = time.perf_counter()

        feat = extract_frame_pocket_features(body, objects)
        self.feature_window.append(feat)

        alert_active = (now - self._last_alert_time) <= self.alert_hold_sec
        latest_evt = self.events[-1] if self.events else None

        if body is None:
            if alert_active and latest_evt is not None:
                return PocketPredictionOutput(
                    risk_score=1.0,
                    stage="ALERTA_FURTO",
                    summary_text=(
                        f"POSSIVEL FURTO: {latest_evt.object_label} -> {latest_evt.pocket_name}!"
                    ),
                    alert_active=True,
                    latest_event=latest_evt,
                    total_events=len(self.events),
                    feature_vector=feat,
                )
            return PocketPredictionOutput(
                risk_score=0.0,
                stage="NORMAL",
                summary_text="AGUARDANDO PESSOA NA CAMERA",
                alert_active=False,
                latest_event=latest_evt,
                total_events=len(self.events),
                feature_vector=feat,
            )

        scale = compute_torso_scale(body)
        grab_radius = max(55.0, scale * 0.48)

        highest_risk = 0.0
        dominant_stage = "NORMAL"
        dominant_text = f"MONITORANDO | EVENTOS: {len(self.events)}"

        for hand in body.hands:
            st = self._hand_states.setdefault(hand.name, HandPocketTracker())
            if not hand.visible:
                continue

            # 1. Verifica se a mão está segurando algum objeto visível neste frame
            held_obj: Optional[TrackedObject] = None
            best_d = grab_radius
            for obj in objects:
                d = obj.distance_to_point(hand.center_px)
                if d <= best_d:
                    best_d = d
                    held_obj = obj

            if held_obj is not None:
                prev_frames = (
                    st.carrying.frames_held + 1
                    if (st.carrying is not None and st.carrying.class_id == held_obj.class_id)
                    else 1
                )
                st.carrying = CarriedItemMemory(
                    track_id=held_obj.track_id,
                    class_id=held_obj.class_id,
                    label=held_obj.label,
                    last_seen_time=now,
                    last_seen_pos=held_obj.center,
                    frames_held=prev_frames,
                )
                # Se estava aguardando confirmação pós-bolso e o objeto saiu junto na mão -> falso alarme cancelado!
                if (
                    st.pending_item is not None
                    and st.pending_item.class_id == held_obj.class_id
                ):
                    st.pending_item = None
                    st.pending_verification_pocket = None
                    st.exited_pocket_time = None

            # 2. Proteção anti-falso-positivo: objeto largado na mesa / fora do bolso
            if st.carrying is not None and held_obj is None:
                if self._is_item_visible_outside_pockets(
                    st.carrying, hand.center_px, body.pockets, objects, grab_radius
                ):
                    st.carrying = None
                elif (
                    st.entered_pocket_name is None
                    and (now - st.carrying.last_seen_time) > self.carry_memory_sec
                ):
                    st.carrying = None

            if st.pending_item is not None:
                if self._is_item_visible_outside_pockets(
                    st.pending_item, hand.center_px, body.pockets, objects, grab_radius
                ):
                    st.pending_item = None
                    st.pending_verification_pocket = None
                    st.exited_pocket_time = None

            # 3. Verifica se a mão está dentro de algum bolso válido
            current_pocket: Optional[PocketZone] = None
            if body.pockets_in_frame:
                for pocket in body.pockets:
                    if pocket.contains_point(hand.center_px, margin=14):
                        current_pocket = pocket
                        break

            # Caso o objeto tenha aparecido diretamente na entrada do bolso junto à mão
            if current_pocket is not None and st.carrying is None:
                for obj in objects:
                    if current_pocket.contains_point(obj.center, margin=20):
                        st.carrying = CarriedItemMemory(
                            track_id=obj.track_id,
                            class_id=obj.class_id,
                            label=obj.label,
                            last_seen_time=now,
                            last_seen_pos=obj.center,
                            frames_held=2,
                        )
                        break

            # 4. Transições de entrada, permanência e saída do bolso
            if current_pocket is not None:
                if st.entered_pocket_name != current_pocket.name:
                    st.entered_pocket_name = current_pocket.name
                    st.entered_pocket_time = now

                dwell = now - (st.entered_pocket_time or now)

                if st.carrying is not None:
                    # Verifica se o objeto já sumiu (ocluído pelo bolso)
                    obj_still_seen_here = any(
                        o.class_id == st.carrying.class_id
                        and (
                            o.distance_to_point(hand.center_px) <= grab_radius
                            or current_pocket.contains_point(o.center, margin=25)
                        )
                        for o in objects
                    )
                    if not obj_still_seen_here and dwell >= self.conceal_dwell_sec:
                        # Ocultou o objeto dentro do bolso e manteve lá dentro!
                        self._register_theft_event(
                            now, hand.name, current_pocket.name, st.carrying, conf=0.92
                        )
                        st.carrying = None
                        st.pending_item = None
                    else:
                        hand_risk = min(0.90, 0.72 + 0.18 * (dwell / self.conceal_dwell_sec))
                        if hand_risk > highest_risk:
                            highest_risk = hand_risk
                            dominant_stage = "NO_BOLSO"
                            dominant_text = (
                                f"SUSPEITA: {st.carrying.label} NO {current_pocket.name}!"
                            )
                else:
                    # Mão vazia no bolso -> risco baixo, sem disparar furto
                    if 0.12 > highest_risk:
                        highest_risk = 0.12
                        dominant_stage = "NORMAL"
                        dominant_text = f"MAO VAZIA NO {current_pocket.name}"

            else:
                # Mão está fora do bolso
                if st.entered_pocket_name is not None:
                    # Acabou de sair do bolso!
                    if st.carrying is not None:
                        st.pending_item = st.carrying
                        st.pending_verification_pocket = st.entered_pocket_name
                        st.exited_pocket_time = now
                        st.carrying = None
                    st.entered_pocket_name = None
                    st.entered_pocket_time = None

                # Verifica janela curta pós-saída do bolso para confirmar que o objeto sumiu lá dentro
                if st.pending_item is not None and st.exited_pocket_time is not None:
                    elapsed_exit = now - st.exited_pocket_time
                    if elapsed_exit >= self.exit_verify_sec:
                        self._register_theft_event(
                            now,
                            hand.name,
                            st.pending_verification_pocket or "BOLSO",
                            st.pending_item,
                            conf=0.96,
                        )
                        st.pending_item = None
                        st.pending_verification_pocket = None
                        st.exited_pocket_time = None
                    else:
                        if 0.88 > highest_risk:
                            highest_risk = 0.88
                            dominant_stage = "VERIFICANDO"
                            dominant_text = (
                                f"VERIFICANDO SAIDA DO {st.pending_verification_pocket}..."
                            )

                # Se estiver segurando um objeto fora do bolso, calcula risco pela proximidade ao bolso
                if st.carrying is not None and body.pockets:
                    min_dist_pocket = min(
                        float(
                            np.hypot(
                                hand.center_px[0] - p.center[0],
                                hand.center_px[1] - p.center[1],
                            )
                        )
                        for p in body.pockets
                    )
                    norm_d = min_dist_pocket / scale
                    if norm_d < 1.8:
                        proximity_factor = 1.0 - (norm_d / 1.8)
                        hand_risk = 0.25 + 0.42 * proximity_factor
                    else:
                        hand_risk = 0.20

                    if hand_risk > highest_risk:
                        highest_risk = hand_risk
                        dominant_stage = "SEGURANDO"
                        dominant_text = f"SEGURANDO {st.carrying.label} ({hand.name})"

        # Recalcula status de alerta caso um novo evento tenha acabado de ser registrado neste frame
        alert_active = (now - self._last_alert_time) <= self.alert_hold_sec
        latest_evt = self.events[-1] if self.events else None

        if alert_active and latest_evt is not None:
            return PocketPredictionOutput(
                risk_score=1.0,
                stage="ALERTA_FURTO",
                summary_text=(
                    f"POSSIVEL FURTO: {latest_evt.object_label} GUARDADO NO {latest_evt.pocket_name}!"
                ),
                alert_active=True,
                latest_event=latest_evt,
                total_events=len(self.events),
                feature_vector=feat,
            )

        return PocketPredictionOutput(
            risk_score=float(np.clip(highest_risk, 0.0, 1.0)),
            stage=dominant_stage,
            summary_text=dominant_text,
            alert_active=False,
            latest_event=latest_evt,
            total_events=len(self.events),
            feature_vector=feat,
        )
