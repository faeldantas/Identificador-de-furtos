"""Congela as classes do YOLO-World e exporta o modelo para NVIDIA TensorRT (.engine) ou ONNX.

Benefícios na GTX 1650:
1. Congela os embeddings de texto das 18 classes ('-baked.pt'), eliminando o carregamento
   do modelo CLIP (338 MB) na inicialização.
2. Compila o grafo neural diretamente para os núcleos CUDA da sua GPU via TensorRT FP16
   ('.engine'), reduzindo latência por frame e uso de VRAM.

Como usar:
  # Exportar para NVIDIA TensorRT (.engine) em 640px FP16 (requer GPU CUDA):
  .\\.venv\\Scripts\\python.exe export_tensorrt.py --format engine --imgsz 640

  # Ou apenas congelar as classes sem CLIP (instantâneo, sem instalar TensorRT):
  .\\.venv\\Scripts\\python.exe export_tensorrt.py --format baked-pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from ultralytics import YOLO, YOLOWorld

from src.detectors.object_tracker import WORLD_PROMPT_TO_LABEL

PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Exportador NVIDIA TensorRT / ONNX para o Identificador de Furtos"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(PROJECT_ROOT / "models" / "yolov8m-worldv2.pt"),
        help="Modelo base (.pt) a ser congelado e exportado",
    )
    parser.add_argument(
        "--backend",
        choices=("world", "yolo11"),
        default="world",
        help="Tipo do modelo: 'world' (congela WORLD_PROMPT_TO_LABEL antes de exportar) ou 'yolo11'",
    )
    parser.add_argument(
        "--format",
        choices=("engine", "onnx", "torchscript", "baked-pt"),
        default="engine",
        help="Formato alvo: 'engine' (NVIDIA TensorRT), 'onnx', 'torchscript' ou 'baked-pt'",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Resolucao fixa do motor compilado (padrao: 640)",
    )
    parser.add_argument(
        "--no-half",
        action="store_true",
        help="Desativa precisao FP16 (usa FP32)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    src_path = Path(args.model)
    src_path.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "engine" and not torch.cuda.is_available():
        print(
            "[ERRO] Exportacao TensorRT (.engine) exige GPU NVIDIA CUDA ativa. "
            "Use --format onnx ou --format baked-pt na CPU.",
            file=sys.stderr,
        )
        return 1

    if args.backend == "world":
        prompts = list(WORLD_PROMPT_TO_LABEL.keys())
        print(f"1/2 Carregando YOLO-World ({src_path.name}) e congelando {len(prompts)} classes...")
        world_model = YOLOWorld(str(src_path))
        world_model.set_classes(prompts)

        baked_pt = src_path.with_name(f"{src_path.stem}-baked.pt")
        world_model.save(str(baked_pt))
        print(f"    Modelo com classes congeladas (sem CLIP em runtime) salvo em: {baked_pt}")

        if args.format == "baked-pt":
            print("\nConcluido! Use --yolo-model models/" + baked_pt.name + " no main.py.")
            return 0

        export_source = YOLO(str(baked_pt))
    else:
        export_source = YOLO(str(src_path))

    use_half = (not args.no_half) and torch.cuda.is_available()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    print(
        f"2/2 Compilando para '{args.format}' (imgsz={args.imgsz}, FP16={use_half}, device={device})..."
    )
    exported_path = export_source.export(
        format=args.format,
        imgsz=args.imgsz,
        half=use_half,
        device=device,
        simplify=True if args.format in ("engine", "onnx") else False,
    )
    print(f"\nMotor compilado com sucesso em: {exported_path}")
    print(
        "O ObjectTracker (main.py) detectara e carregara o arquivo .engine automaticamente na GPU!"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
