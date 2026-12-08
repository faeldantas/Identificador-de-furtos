# Identificador de Furtos — Visão Computacional

Projeto incremental em Python usando Visão Computacional open-source (**OpenCV**, **MediaPipe**, **scikit-learn**, **YOLO** e **PyTorch**) para identificar ações suspeitas (como guardar objetos no bolso) a partir da webcam.

## Roteiro de Desenvolvimento

- [x] **Passo 1 — Ambiente e Teste de Câmera:** Estrutura modular, ambiente `.venv` e captura em tempo real com HUD de FPS.
- [x] **Passo 2 — Mão Aberta vs. Mão Fechada (Geométrico):** Extração dos 21 pontos da mão com MediaPipe Tasks (`HandLandmarker`) e classificação geométrica.
- [x] **Passo 3 — Pipeline de Machine Learning na Mão:** Extração de 52 features invariantes (`hand_features.py`), coleta rotulada (`collect_hand_data.py`), treino/avaliação Random Forest (`train_hand_model.py`) e inferência ao vivo (`main.py`).
- [ ] **Passo 4 — Zona do Bolso + Rastreamento de Objetos:** MediaPipe Pose (quadril/bolso) + YOLO (`ByteTrack`) para objetos.
- [ ] **Passo 5 — Previsão Temporal de "Objeto no Bolso":** Máquina de estados + modelo sequencial para prever ocultação de objeto no bolso.

## Como Executar a Pipeline de ML (Passo 3)

No seu terminal (PowerShell), dentro da pasta do projeto:

```powershell
# 1. Coletar amostras da sua mão ([1] Aberta, [2] Fechada, [Q] Salvar)
.\.venv\Scripts\python.exe collect_hand_data.py

# 2. Treinar e avaliar o modelo Random Forest
.\.venv\Scripts\python.exe train_hand_model.py

# 3. Rodar ao vivo (pressione [M] para alternar entre ML e Geométrico)
.\.venv\Scripts\python.exe main.py
```
