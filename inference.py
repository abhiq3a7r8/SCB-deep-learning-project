
import os
import time

import cv2
import torch
from ultralytics import YOLO

from config import (
    SNAPSHOT,
    SNAPSHOT_DIR,
    SNAPSHOT_INTERVAL,
    VIDEO_URL,
    YOLO_MODEL,
)

SAVE_INTERVAL = 0.1

SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading YOLO model...", flush=True)

model = YOLO(YOLO_MODEL)

results = model.predict(
    source=VIDEO_URL,
    imgsz=640,
    conf=0.25,
    iou=0.45,
    device=0 if torch.cuda.is_available() else "cpu",
    stream=True,
    verbose=False,
)

temp = SNAPSHOT.with_name("snapshot_temp.jpg")

last_save = 0.0
last_snapshot = 0.0

print("Camera inference started.", flush=True)

for result in results:
    now = time.monotonic()

    if now - last_save < SAVE_INTERVAL:
        continue

    frame = result.plot(line_width=2)

    # Update live classroom feed
    cv2.imwrite(str(temp), frame)

    try:
        os.replace(temp, SNAPSHOT)
    except PermissionError:
        continue

    last_save = now

    # Save historical snapshot every 5 seconds
    if now - last_snapshot >= SNAPSHOT_INTERVAL:
        filename = f"{time.time_ns()}.jpg"

        cv2.imwrite(
            str(SNAPSHOT_DIR / filename),
            frame,
        )

        last_snapshot = now
