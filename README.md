# Identificador de Furtos — Visão Computacional

Projeto completo em Python usando Visão Computacional open-source (**OpenCV**, **MediaPipe**, **scikit-learn**, **YOLO11 + ByteTrack** e **PyTorch**) para identificar abertura/fechamento de mão e prever ocultação de objetos no bolso (possível furto) pela webcam.

## Roteiro Concluído

- [x] **Passo 1 — Ambiente e Teste de Câmera:** Estrutura modular, ambiente `.venv` e captura em tempo real com HUD de FPS.
- [x] **Passo 2 — Mão Aberta vs. Mão Fechada (Geométrico):** Extração dos 21 pontos da mão (`HandLandmarker`) e classificação geométrica.
- [x] **Passo 3 — Pipeline de Machine Learning na Mão:** Extração de 52 features invariantes, coleta rotulada, treino Random Forest e inferência ao vivo.
- [x] **Passo 4 — Zona do Bolso + Rastreamento de Objetos:** MediaPipe Pose (`pose_landmarker_lite.task`) mapeando mãos e bolsos dinamicamente + YOLO11 (`ByteTrack`).
- [x] **Passo 5 — Previsão Temporal de "Objeto no Bolso":** Motor espaço-temporal (`PocketTheftPredictor`) com medidor de risco `0–100%`, proteção anti-falso-positivo e pipeline de Deep Learning Temporal (`PocketGRU` em PyTorch).

## Como Executar o Detector Principal

```powershell
.\.venv\Scripts\python.exe main.py
```

### Atalhos na janela do vídeo
- **`R`**: Limpa alertas ativos e zera o contador de eventos.
- **`H`**: Alterna entre o **Detector de Furto no Bolso (Passo 5)** e o **Detector de Mão Aberta/Fechada (Passos 2/3)**.
- **`M`** *(no Modo Mão)*: Alterna entre `[ML]` (Random Forest) e `[GEO]` (Regra Geométrica).
- **`Q`** ou **`ESC`**: Sai do programa.

## (Opcional) Treinar sua própria Rede Neural Temporal (PyTorch GRU)

```powershell
# 1. Gravar clipes de 25 frames ([1] Guardando no bolso | [2] Ação normal)
.\.venv\Scripts\python.exe collect_pocket_sequences.py

# 2. Treinar a rede recorrente GRU em PyTorch (salva models/pocket_gru.pt)
.\.venv\Scripts\python.exe train_pocket_model.py
```
