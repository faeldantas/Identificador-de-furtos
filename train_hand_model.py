"""Etapa 2 da Pipeline de ML: Treinamento, Validação e Salvamento do Classificador.

Lê o arquivo CSV gerado por collect_hand_data.py, separa em Treino (80%) e Teste (20%),
treina um modelo RandomForest, exibe métricas completas e salva o modelo em models/.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.logic.hand_features import get_feature_names
from src.logic.hand_ml import LABEL_TO_TEXT

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw_sequences" / "hand_dataset.csv"
OUTPUT_MODEL_PATH = PROJECT_ROOT / "models" / "hand_classifier.joblib"


def load_dataset(csv_path: Path) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset nao encontrado em {csv_path}.\n"
            "Execute primeiro: .\\.venv\\Scripts\\python.exe collect_hand_data.py"
        )

    expected_features = get_feature_names()
    X_rows: List[List[float]] = []
    y_rows: List[int] = []

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            y_rows.append(int(row["label"]))
            X_rows.append([float(row[col]) for col in expected_features])

    return (
        np.array(X_rows, dtype=np.float32),
        np.array(y_rows, dtype=np.int32),
        expected_features,
    )


def main() -> int:
    print("=== TREINAMENTO DO CLASSIFICADOR DE MAO (PASSO 3) ===\n")
    try:
        X, y, feature_names = load_dataset(DATASET_PATH)
    except FileNotFoundError as err:
        print(f"[ERRO] {err}", file=sys.stderr)
        return 1

    classes, counts = np.unique(y, return_counts=True)
    print(f"Total de amostras carregadas: {len(y)} ({X.shape[1]} features por amostra)")
    for cls, cnt in zip(classes, counts):
        print(f" - Classe {cls} ({LABEL_TO_TEXT.get(int(cls), '?')}): {cnt} amostras")

    if len(classes) < 2 or min(counts) < 10:
        print(
            "\n[ERRO] Precisamos de pelo menos 10 amostras de cada classe "
            "(MAO ABERTA e MAO FECHADA) para treinar e validar com seguranca.",
            file=sys.stderr,
        )
        return 1

    # 1. Divisão estratificada Treino (80%) vs Teste (20%)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # 2. Treinamento do Random Forest (rápido, robusto e interpretável)
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # 3. Avaliação no conjunto de Teste + Validação Cruzada (5-Fold)
    y_pred = clf.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    n_splits = min(5, int(min(counts)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")

    print(f"\n--- Resultados da Avaliacao ---")
    print(f"Acuracia no Teste (20% nao vistos): {test_acc * 100:.2f}%")
    print(
        f"Validacao Cruzada ({n_splits}-Fold):       "
        f"{cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)"
    )

    print("\nMatriz de Confusao (Linhas = Real, Colunas = Previsto):")
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    print(f"                 Prev FECHADA   Prev ABERTA")
    print(f"Real FECHADA        {cm[0, 0]:5d}          {cm[0, 1]:5d}")
    print(f"Real ABERTA         {cm[1, 0]:5d}          {cm[1, 1]:5d}")

    print("\nRelatorio por Classe:")
    print(
        classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=[LABEL_TO_TEXT[0], LABEL_TO_TEXT[1]],
            digits=3,
        )
    )

    # 4. Mostrar o que o modelo aprendeu (Feature Importance)
    importances = clf.feature_importances_
    top_indices = np.argsort(importances)[::-1][:8]
    print("Top 8 atributos (features) mais importantes aprendidos pelo modelo:")
    for rank, idx in enumerate(top_indices, start=1):
        print(f"  {rank}. {feature_names[idx]:<26} -> importancia: {importances[idx]:.4f}")

    # 5. Salvar artefato final para inferência ao vivo no main.py
    OUTPUT_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": clf,
            "feature_names": feature_names,
            "label_map": LABEL_TO_TEXT,
        },
        OUTPUT_MODEL_PATH,
    )
    print(f"\nModelo salvo com sucesso em: {OUTPUT_MODEL_PATH}")
    print("Agora rode: .\\.venv\\Scripts\\python.exe main.py para testar a previsao ao vivo!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
