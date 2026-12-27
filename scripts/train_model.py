"""CLI script to fine-tune a YOLOv8 model on a marine debris dataset."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a custom YOLOv8 marine debris detector."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "dataset" / "data.yaml",
        help="Path to YOLOv8 dataset data.yaml file.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs (default: 25).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Training image size (default: 640).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=8,
        help="Batch size (default: 8).",
    )
    parser.add_argument(
        "--base-model",
        type=Path,
        default=MODELS_DIR / "yolov8n.pt",
        help="Base YOLO weights path (default: models/yolov8n.pt).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=MODELS_DIR / "marine_debris_model.pt",
        help="Destination path for best trained weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.data.exists():
        print(f"[ERROR] Dataset config not found: {args.data}")
        print(
            "Download a YOLOv8 marine debris dataset (e.g., from Roboflow Universe) "
            "and pass its data.yaml path via --data."
        )
        return

    base_model_arg = str(args.base_model) if args.base_model.exists() else "yolov8n.pt"
    print(f"[INFO] Starting training with base model: {base_model_arg}")
    model = YOLO(base_model_arg)

    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=0,  # Keeps DataLoader stable on Windows
        name="marine_debris_run",
    )

    best_weights = Path(str(results.save_dir)) / "weights" / "best.pt"
    if best_weights.exists():
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_weights, args.output)
        print(f"[DONE] Saved trained model to: {args.output}")
        print("app.py will load this model automatically in Auto mode.")
    else:
        print(f"[WARN] Training finished, but best.pt was not found at {best_weights}.")


if __name__ == "__main__":
    main()
