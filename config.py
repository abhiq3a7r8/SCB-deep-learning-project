import os
from pathlib import Path

BASE = Path(__file__).resolve().parent


def _env(name, default):
    value = os.getenv(name)
    if value is None or not value.strip():
        return str(default)
    return value.strip()


def _path_env(name, default):
    return Path(_env(name, default)).expanduser()


# IP Webcam
CAMERA = _env("CAMERA_URL", "http://100.110.33.38:8080").rstrip("/")
VIDEO_URL = f"{CAMERA}/video"

# Models
# train.py copies its best checkpoint to models/best.pt. Fall back to the
# legacy training output when that canonical copy does not exist yet.
_CANONICAL_YOLO = BASE / "models/best.pt"
_LEGACY_YOLO = (
    BASE / "runs/detect/runs/detect/"
    "yolo26s_classroom_augmented/weights/best.pt"
)
YOLO_MODEL = _path_env(
    "YOLO_MODEL",
    _CANONICAL_YOLO if _CANONICAL_YOLO.exists() else _LEGACY_YOLO,
)

# Model name for openai-whisper (e.g. tiny, base, small, medium, large)
WHISPER_MODEL = _env("WHISPER_MODEL", "base")
LANGUAGE = _env("LANGUAGE", "en")

TITLE_MODEL = _env("TITLE_MODEL", "google/flan-t5-base")

# Files
SNAPSHOT = _path_env("SNAPSHOT", BASE / "snapshot.jpg")
TRANSCRIPT = _path_env("TRANSCRIPT", BASE / "transcript.txt")
TOPICS = _path_env("TOPICS", BASE / "topics.jsonl")

# Timestamped classroom snapshots
SNAPSHOT_DIR = _path_env("SNAPSHOT_DIR", BASE / "snapshots")

# Topic generation interval (seconds)
SUMMARY_INTERVAL = int(_env("SUMMARY_INTERVAL", 30))

# Save one historical snapshot every N seconds
SNAPSHOT_INTERVAL = int(_env("SNAPSHOT_INTERVAL", 5))
