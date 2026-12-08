"""Treinamento da Rede Neural Recorrente (PyTorch GRU) para prever ocultação no bolso."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from src.logic.pocket_gru import PocketGRU

PROJECT_ROOT = Path(__file__).resolve().parent
SEQUENCES_PATH = PROJECT_ROOT / "data" / "raw_sequences" / "pocket_sequences.npz"
MODEL_OUT_PATH = PROJECT_ROOT / "models" / "pocket_gru.pt"


def main() -> int:
    print("=== TREINAMENTO DA REDE NEURAL TEMPORAL (PyTorch GRU) ===\n")
    if not SEQUENCES_PATH.exists():
        print(
            f"[ERRO] Dataset nao encontrado em {SEQUENCES_PATH}.\n"
            "Grave clipes primeiro com: .\\.venv\\Scripts\\python.exe collect_pocket_sequences.py",
            file=sys.stderr,
        )
        return 1

    data = np.load(SEQUENCES_PATH)
    X = data["X"].astype(np.float32)  # (N, seq_len, 10)
    y = data["y"].astype(np.int64)    # (N,)

    classes, counts = np.unique(y, return_counts=True)
    print(f"Clipes carregados: {len(y)} | Formato de cada clipe: {X.shape[1]} frames x {X.shape[2]} features")
    for cls, cnt in zip(classes, counts):
        lbl = "GUARDANDO NO BOLSO" if cls == 1 else "ACAO NORMAL"
        print(f" - Classe {cls} ({lbl}): {cnt} clipes")

    if len(classes) < 2 or min(counts) < 4:
        print(
            "\n[ERRO] Grave pelo menos 4 clipes de cada classe ([1] Bolso e [2] Normal) para treinar.",
            file=sys.stderr,
        )
        return 1

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )

    torch.manual_seed(42)
    train_ds = TensorDataset(
        torch.from_numpy(X_train), torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1)
    )
    train_loader = DataLoader(train_ds, batch_size=min(16, len(train_ds)), shuffle=True)

    seq_len, input_dim = int(X.shape[1]), int(X.shape[2])
    model = PocketGRU(input_dim=input_dim, hidden_dim=32)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)

    epochs = 60
    model.train()
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(bx)
        if epoch in (1, 20, 40, epochs):
            print(f" Epoca {epoch:2d}/{epochs} -> Loss: {epoch_loss / len(train_ds):.4f}")

    model.eval()
    with torch.no_grad():
        logits_test = model(torch.from_numpy(X_test))
        probs_test = torch.sigmoid(logits_test).squeeze(1).numpy()
        preds_test = (probs_test >= 0.5).astype(np.int64)

    acc = accuracy_score(y_test, preds_test)
    print(f"\nAcuracia nos clipes de Teste: {acc * 100:.2f}%\n")
    print(
        classification_report(
            y_test,
            preds_test,
            labels=[0, 1],
            target_names=["ACAO NORMAL", "GUARDANDO NO BOLSO"],
            digits=3,
            zero_division=0,
        )
    )

    MODEL_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "seq_len": seq_len,
            "input_dim": input_dim,
            "hidden_dim": 32,
        },
        MODEL_OUT_PATH,
    )
    print(f"Rede Neural Temporal salva em: {MODEL_OUT_PATH}")
    print("O main.py carregara esse modelo automaticamente na proxima execucao!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
