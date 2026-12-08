# Identificador de Furtos — Visão Computacional

Projeto incremental em Python usando Visão Computacional open-source (**OpenCV**, **MediaPipe**, **YOLO** e **PyTorch / scikit-learn**) para identificar ações suspeitas (como guardar objetos no bolso) a partir da webcam.

## Roteiro de Desenvolvimento

- [x] **Passo 1 — Ambiente e Teste de Câmera:** Estrutura modular, ambiente `.venv` e captura em tempo real com HUD de FPS.
- [x] **Passo 2 — Mão Aberta vs. Mão Fechada (Geométrico):** Extração dos 21 pontos da mão com MediaPipe Tasks (`HandLandmarker`) e classificação em tempo real (`MAO ABERTA`, `MAO FECHADA`, `SEMI-ABERTA`).
- [ ] **Passo 3 — Mini-Modelo Supervisionado na Mão:** Coleta de coordenadas + classificador treinado em tempo real.
- [ ] **Passo 4 — Zona do Bolso + Rastreamento de Objetos:** MediaPipe Pose (quadril/bolso) + YOLO (`ByteTrack`) para objetos.
- [ ] **Passo 5 — Previsão Temporal de "Objeto no Bolso":** Máquina de estados + modelo sequencial para prever ocultação de objeto no bolso.

## Como Executar

No seu terminal (PowerShell), dentro da pasta do projeto:

```powershell
.\.venv\Scripts\python.exe main.py
```

*(Ou dê dois cliques em `rodar.bat`.)* Pressione **Q** ou **ESC** na janela do vídeo para sair.
