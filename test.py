
import torch
from ultralytics import YOLO

from config import BASE, YOLO_MODEL

# ==========================================
# CONFIGURATION
# ==========================================

MODEL = YOLO_MODEL
DATASET = BASE / "data.yaml"

IMAGE_SIZE = 640
BATCH_SIZE = 8

DEVICE = 0 if torch.cuda.is_available() else "cpu"

PROJECT = BASE / "runs" / "detect"
NAME = "yolo26s_classroom_test"

# ==========================================
# GPU CHECK
# ==========================================

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

if not MODEL.exists():
    raise FileNotFoundError(f"Model weights not found: {MODEL}")

model = YOLO(str(MODEL))

# ==========================================
# TEST / EVALUATION
# ==========================================

results = model.val(
    data=str(DATASET),

    # IMPORTANT: Evaluate on test split
    split="test",

    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=DEVICE,

    # Evaluation settings
    conf=0.001,
    iou=0.6,
    max_det=300,

    # Generate outputs
    plots=True,
    save_json=True,
    save_hybrid=False,

    # Output
    project=str(PROJECT),
    name=NAME,
    exist_ok=False,

    workers=0,
    verbose=True
)

# ==========================================
# PRINT METRICS
# ==========================================

print("\n" + "=" * 50)
print("             TEST RESULTS")
print("=" * 50)

print(f"mAP50:       {results.box.map50:.4f}")
print(f"mAP50-95:    {results.box.map:.4f}")
print(f"Precision:   {results.box.mp:.4f}")
print(f"Recall:      {results.box.mr:.4f}")

print("\nPer-class mAP50:")
for class_index, ap in zip(results.box.ap_class_index, results.box.ap50):
    print(f"{model.names[int(class_index)]}: {ap:.4f}")

evaluated = {int(index) for index in results.box.ap_class_index}
for index, name in model.names.items():
    if index not in evaluated:
        print(f"{name}: n/a (no instances in test split)")

print("\n" + "=" * 50)
print("Testing completed!")
print(f"Results saved in: {results.save_dir}")
print("=" * 50)
