"""Motor espaço-temporal para prever ocultação de objetos no bolso (Passo 5 — v2).

Melhorias para cenário de supermercado:
1. Itens pessoais (Celular, Carteira, Chaves) são reconhecidos e NÃO disparam alerta de furto;
   qualquer outro objeto portátil dispara monitoramento e alerta.
2. Interação com o bolso NÃO exige mais o centro exato da mão dentro do retângulo:
   qualquer ponto da mão (dedos, palma ou pulso) OU a sobreposição da caixa do próprio
   objeto com a zona do bolso já caracteriza entrada no bolso.
3. Confirmação primária focada no retorno da mão vazia após o objeto ser colocado/ocultado
   no bolso (além de checar que o objeto não foi deixado visível fora do bolso).
4. Janela temporal padrão ampliada para 60 frames (~3 a 4 segundos).
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from src.detectors.object_tracker import TrackedObject
from src.detectors.pose_detector import DetectedBody, HandAnchor, PocketZone

NUM_TEMPORAL_FEATURES = 10
DEFAULT_SEQ_LEN = 60


@dataclass
class CarriedItemMemory:
    """Memória temporal de um objeto visto recentemente em uma das mãos."""

    track_id: int
    class_id: int
    label: str
    last_seen_time: float
    last_seen_pos: Tuple[int, int]
    is_personal: bool = False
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
    stage: str                      # "NORMAL", "ITEM_PESSOAL", "SEGURANDO", "NO_BOLSO", "VERIFICANDO", "ALERTA_FURTO"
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


def hand_distance_to_object(hand: HandAnchor, obj: TrackedObject) -> float:
    """Menor distância entre qualquer ponto da mão (palma, pulso, dedos) e a caixa do objeto."""
    return min(obj.distance_to_point(pt) for pt in hand.all_points)


def hand_interacts_with_pocket(
    hand: HandAnchor,
    pocket: PocketZone,
    held_obj: Optional[TrackedObject] = None,
    hand_margin: int = 26,
    obj_margin: int = 22,
) -> bool:
    """Retorna True se dedos/palma/pulso da mão OU a caixa do objeto segurado tocarem o bolso."""
    if any(pocket.contains_point(pt, margin=hand_margin) for pt in hand.all_points):
        return True
    if held_obj is not None and pocket.intersects_bbox(held_obj.bbox, margin=obj_margin):
        return True
    return False


def extract_frame_pocket_features(
    body: Optional[DetectedBody],
    objects: List[TrackedObject],
    ignore_personal: bool = True,
) -> np.ndarray:
    """Extrai 10 features normalizadas do frame atual para sequências temporais (PyTorch GRU)."""
    monitored_objs = [o for o in objects if not (ignore_personal and o.is_personal)]

    if body is None or not body.pockets:
        return np.array(
            [3.0, 0.0, 3.0, 0.0, 3.0, float(bool(monitored_objs)), 0.0, 0.0, 0.0, 0.0],
            dtype=np.float32,
        )

    scale = compute_torso_scale(body)
    min_hand_pocket = 3.0
    hand_in_pocket = 0.0
    for hand in body.hands:
        if not hand.visible:
            continue
        for pocket in body.pockets:
            d = min(
                float(np.hypot(pt[0] - pocket.center[0], pt[1] - pocket.center[1])) / scale
                for pt in hand.all_points
            )
            min_hand_pocket = min(min_hand_pocket, d)
            if hand_interacts_with_pocket(hand, pocket):
                hand_in_pocket = 1.0

    min_hand_obj = 3.0
    obj_held = 0.0
    min_obj_pocket = 3.0
    grab_radius = max(60.0, scale * 0.50)

    for obj in monitored_objs:
        for hand in body.hands:
            if not hand.visible:
                continue
            d_px = hand_distance_to_object(hand, obj)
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
            1.0 if monitored_objs else 0.0,
            *rel_coords,
        ],
        dtype=np.float32,
    )


class PocketTheftPredictor:
    """Analisa a dinâmica temporal entre mãos, objetos monitorados e bolsos."""

    def __init__(
        self,
        carry_memory_sec: float = 2.6,
        exit_verify_sec: float = 0.35,
        conceal_dwell_sec: float = 2.0,
        alert_hold_sec: float = 4.5,
        sequence_len: int = DEFAULT_SEQ_LEN,
        ignore_personal: bool = True,
        min_frames_held: int = 3,
    ) -> None:
        self.carry_memory_sec = carry_memory_sec
        self.exit_verify_sec = exit_verify_sec
        self.conceal_dwell_sec = conceal_dwell_sec
        self.alert_hold_sec = alert_hold_sec
        self.sequence_len = sequence_len
        self.ignore_personal = ignore_personal
        self.min_frames_held = min_frames_held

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

    def has_active_interaction(self) -> bool:
        """Retorna True se alguma mão estiver carregando objeto, no bolso ou aguardando verificação."""
        return any(
            st.carrying is not None
            or st.entered_pocket_name is not None
            or st.pending_item is not None
            for st in self._hand_states.values()
        )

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
        hand: HandAnchor,
        pockets: List[PocketZone],
        objects: List[TrackedObject],
        grab_radius: float,
    ) -> bool:
        """Retorna True se o objeto estiver visível fora do bolso e longe da mão."""
        for obj in objects:
            same_item = obj.track_id == item.track_id or obj.class_id == item.class_id
            if not same_item:
                continue
            in_any_pocket = any(p.intersects_bbox(obj.bbox, margin=22) for p in pockets)
            near_this_hand = hand_distance_to_object(hand, obj) <= (grab_radius * 1.25)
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

        feat = extract_frame_pocket_features(
            body, objects, ignore_personal=self.ignore_personal
        )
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
        grab_radius = max(60.0, scale * 0.50)

        highest_risk = 0.0
        dominant_stage = "NORMAL"
        dominant_text = f"MONITORANDO | ALERTAS: {len(self.events)}"

        for hand in body.hands:
            st = self._hand_states.setdefault(hand.name, HandPocketTracker())
            if not hand.visible:
                continue

            # 1. Verifica qual objeto está mais próximo de qualquer ponto desta mão
            held_obj: Optional[TrackedObject] = None
            best_d = grab_radius
            for obj in objects:
                d = hand_distance_to_object(hand, obj)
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
                    is_personal=held_obj.is_personal,
                    frames_held=prev_frames,
                )
                # Se a mão retornou segurando o objeto de volta -> não foi guardado no bolso!
                if (
                    st.pending_item is not None
                    and st.pending_item.class_id == held_obj.class_id
                ):
                    st.pending_item = None
                    st.pending_verification_pocket = None
                    st.exited_pocket_time = None

            # 2. Proteção anti-falso-positivo: objeto deixado fora do bolso (ex.: na mesa/prateleira)
            # Se a mão estiver FECHADA (segurando objeto pequeno com oclusão dos dedos), estende a memória de carga.
            carry_timeout = (
                self.carry_memory_sec * 1.5
                if hand.hand_state == "MAO FECHADA"
                else self.carry_memory_sec
            )
            if st.carrying is not None and held_obj is None:
                if self._is_item_visible_outside_pockets(
                    st.carrying, hand, body.pockets, objects, grab_radius
                ):
                    st.carrying = None
                elif (
                    st.entered_pocket_name is None
                    and (now - st.carrying.last_seen_time) > carry_timeout
                ):
                    st.carrying = None

            if st.pending_item is not None:
                if self._is_item_visible_outside_pockets(
                    st.pending_item, hand, body.pockets, objects, grab_radius
                ):
                    st.pending_item = None
                    st.pending_verification_pocket = None
                    st.exited_pocket_time = None

            # 3. Interação com o bolso (por dedos/palma/pulso OU caixa do objeto tocando o bolso)
            current_pocket: Optional[PocketZone] = None
            if body.pockets_in_frame:
                for pocket in body.pockets:
                    if hand_interacts_with_pocket(hand, pocket, held_obj=held_obj):
                        current_pocket = pocket
                        break

            # Se um objeto tocar diretamente a entrada do bolso enquanto esta mão está por perto
            if current_pocket is not None and st.carrying is None:
                for obj in objects:
                    if current_pocket.intersects_bbox(obj.bbox, margin=22):
                        st.carrying = CarriedItemMemory(
                            track_id=obj.track_id,
                            class_id=obj.class_id,
                            label=obj.label,
                            last_seen_time=now,
                            last_seen_pos=obj.center,
                            is_personal=obj.is_personal,
                            frames_held=2,
                        )
                        break

            # 4. Se for ITEM PESSOAL (ex.: Celular, Carteira, Chaves) e ignore_personal=True -> não alerta!
            carrying_ignored_personal = (
                st.carrying is not None and st.carrying.is_personal and self.ignore_personal
            )

            # 5. Transições de entrada, permanência e retorno da mão vazia
            # Só considera carga confirmada se o objeto foi visto na mão por >= min_frames_held
            confirmed_carrying = (
                st.carrying is not None and st.carrying.frames_held >= self.min_frames_held
            )
            if current_pocket is not None:
                if st.entered_pocket_name != current_pocket.name:
                    st.entered_pocket_name = current_pocket.name
                    st.entered_pocket_time = now

                dwell = now - (st.entered_pocket_time or now)

                if carrying_ignored_personal and st.carrying is not None:
                    if highest_risk == 0.0:
                        dominant_stage = "ITEM_PESSOAL"
                        dominant_text = (
                            f"ITEM PESSOAL ({st.carrying.label}) NO {current_pocket.name} - IGNORADO"
                        )
                elif confirmed_carrying and st.carrying is not None:
                    obj_still_seen_here = any(
                        o.class_id == st.carrying.class_id
                        and (
                            hand_distance_to_object(hand, o) <= grab_radius
                            or current_pocket.intersects_bbox(o.bbox, margin=22)
                        )
                        for o in objects
                    )
                    if not obj_still_seen_here and dwell >= self.conceal_dwell_sec:
                        self._register_theft_event(
                            now, hand.name, current_pocket.name, st.carrying, conf=0.92
                        )
                        st.carrying = None
                        st.pending_item = None
                    else:
                        hand_risk = min(0.88, 0.68 + 0.20 * (dwell / self.conceal_dwell_sec))
                        if hand_risk > highest_risk:
                            highest_risk = hand_risk
                            dominant_stage = "NO_BOLSO"
                            dominant_text = (
                                f"OBJETO ({st.carrying.label}) NA REGIAO DO {current_pocket.name}!"
                            )
                else:
                    empty_risk = 0.05 if hand.hand_state == "MAO ABERTA" else 0.10
                    if empty_risk > highest_risk:
                        highest_risk = empty_risk
                        dominant_stage = "NORMAL"
                        state_hint = "ABERTA/VAZIA" if hand.hand_state == "MAO ABERTA" else "VAZIA"
                        dominant_text = f"MAO {state_hint} NO {current_pocket.name}"

            else:
                # Mão saiu / afastou-se da zona do bolso
                if st.entered_pocket_name is not None:
                    if confirmed_carrying and st.carrying is not None and not carrying_ignored_personal:
                        st.pending_item = st.carrying
                        st.pending_verification_pocket = st.entered_pocket_name
                        st.exited_pocket_time = now
                        st.carrying = None
                    elif carrying_ignored_personal or not confirmed_carrying:
                        st.carrying = None
                    st.entered_pocket_name = None
                    st.entered_pocket_time = None

                # Confirmação principal: a mão retornou VAZIA após guardar objeto no bolso!
                # Se os 21 pontos confirmarem MAO ABERTA ao sair, acelera e eleva a confiança da detecção.
                # Se a mão sair ainda FECHADA (pode ainda estar segurando o item no punho), aguarda um pouco mais.
                if st.pending_item is not None and st.exited_pocket_time is not None:
                    elapsed_exit = now - st.exited_pocket_time
                    hand_is_empty = held_obj is None or (
                        held_obj.is_personal and self.ignore_personal
                    )
                    if hand.hand_state == "MAO ABERTA":
                        needed_verify = min(0.15, self.exit_verify_sec)
                        confirm_conf = 0.99
                    elif hand.hand_state == "MAO FECHADA":
                        needed_verify = self.exit_verify_sec * 1.5
                        confirm_conf = 0.90
                    else:
                        needed_verify = self.exit_verify_sec
                        confirm_conf = 0.96

                    if elapsed_exit >= needed_verify and hand_is_empty:
                        self._register_theft_event(
                            now,
                            hand.name,
                            st.pending_verification_pocket or "BOLSO",
                            st.pending_item,
                            conf=confirm_conf,
                        )
                        st.pending_item = None
                        st.pending_verification_pocket = None
                        st.exited_pocket_time = None
                    else:
                        if 0.88 > highest_risk:
                            highest_risk = 0.88
                            dominant_stage = "VERIFICANDO"
                            dominant_text = (
                                f"VERIFICANDO RETORNO DA MAO ({st.pending_verification_pocket})..."
                            )

                # Se estiver segurando um item fora do bolso
                if st.carrying is not None and body.pockets:
                    if carrying_ignored_personal:
                        if highest_risk == 0.0:
                            dominant_stage = "ITEM_PESSOAL"
                            dominant_text = f"ITEM PESSOAL NA MAO: {st.carrying.label} (IGNORADO)"
                    else:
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
                            hand_risk = 0.25 + 0.40 * proximity_factor
                        else:
                            hand_risk = 0.20

                        if hand_risk > highest_risk:
                            highest_risk = hand_risk
                            dominant_stage = "SEGURANDO"
                            dominant_text = f"SEGURANDO {st.carrying.label} ({hand.name})"

        alert_active = (now - self._last_alert_time) <= self.alert_hold_sec
        latest_evt = self.events[-1] if self.events else None

        if alert_active and latest_evt is not None:
            return PocketPredictionOutput(
                risk_score=1.0,
                stage="ALERTA_FURTO",
                summary_text=(
                    f"POSSIVEL FURTO: {latest_evt.object_label} NO {latest_evt.pocket_name} (MAO VAZIA)!"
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
