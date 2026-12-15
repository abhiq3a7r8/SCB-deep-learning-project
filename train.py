import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from config import BASE

# Configuration
DATASET = BASE / "data.yaml"
MODEL = BASE / "yolo26s.pt"

# Canonical checkpoint location read by config.YOLO_MODEL / inference.py
OUTPUT = BASE / "models" / "best.pt"

PROJECT = BASE / "runs" / "detect"
NAME = "classroom_detection"

# Check GPU
print("CUDA available:", torch.cuda.is_available())

# Load model
model = YOLO(str(MODEL))

# Train model
results = model.train(
    data=str(DATASET),
    epochs=150,
    imgsz=640,
    batch=8,
    device=0 if torch.cuda.is_available() else "cpu",

    # Optimizer
    optimizer="AdamW",
    lr0=0.001,

    # Training
    patience=30,
    workers=0,
    plots=True,

    # Absolute project path keeps Ultralytics from nesting runs/detect/...
    project=str(PROJECT),
    name=NAME
)

# Publish the best checkpoint at a stable path
best = Path(results.save_dir) / "weights" / "best.pt"

if best.exists():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, OUTPUT)
    print(f"Best model copied to: {OUTPUT}")
else:
    print(f"Best model not found at: {best}")

print("Training completed!")
print(f"Results: {results.save_dir}")
