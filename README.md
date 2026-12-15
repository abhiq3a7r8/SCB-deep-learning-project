# BDA-LAB-01 — Classroom Monitoring & Lecture Notes

Live classroom dashboard built on Streamlit. A YOLO detector watches an
IP-webcam feed, Whisper transcribes the microphone, and a small
sequence-to-sequence model turns the growing transcript into short lecture
topics. Each topic is stored with a still frame of the classroom so the
lecture can be reviewed afterwards.

The same repository contains the offline pipeline that produced the
detector: dataset splitting and augmentation, training and evaluation.

```
        IP webcam (/video)                microphone
                |                            |
          inference.py                  transcribe.py
          YOLO predict                  Whisper + Silero VAD
                |                            |
        snapshot.jpg                 transcript.txt  (append-only)
        snapshots/*.jpg                      |
                |                            |
                +--------- summarize.py ------+
                          flan-t5-base every 30 s
                                |
                          topics.jsonl  (topic + snapshot path)
                                |
                          app.py (Streamlit dashboard)
```

## Repository layout

| Path | Purpose |
| --- | --- |
| `app.py` | Streamlit dashboard; starts/stops the three worker processes, shows the feed, transcript and topic history |
| `config.py` | Paths, camera URL, model names and intervals; every setting can be overridden with an environment variable |
| `inference.py` | YOLO worker: reads `CAMERA/video`, annotates frames, writes `snapshot.jpg` and timestamped frames in `snapshots/` |
| `transcribe.py` | Audio worker: records 5 s chunks, filters silence with Silero VAD, transcribes with Whisper, appends to `transcript.txt` |
| `summarize.py` | Topic worker: every 30 s summarises new transcript lines into a 3–8 word topic, appends to `topics.jsonl` |
| `augment.py` | Offline: creates 3 augmented copies of every training image + YOLO labels |
| `scripts/make_test_split.py` | Offline: deterministically moves one third of the validation set into `images/test` |
| `train.py` | Offline: fine-tunes `yolo26s.pt` on `data.yaml`, copies best weights to `models/best.pt` |
| `test.py` | Offline: evaluates `models/best.pt` on the `test` split |
| `data.yaml` | Dataset descriptor (train/val/test splits + class names) |
| `dataset.sha256` | SHA-256 manifest of the 1530 dataset files, for verifying a restored copy |
| `yolo26s.pt` | Base checkpoint used as the starting point for training |
| `images/{train,val,test}` | Images; `images/train` also holds the `_aug*` copies |
| `labels/{train,val,test}` | YOLO-format labels (`class x_center y_center width height`) |
| `models/` | Canonical location for `best.pt` (weights are not tracked) |
| `runs/` | Ultralytics training/evaluation outputs |
| `snapshot.jpg`, `snapshots/`, `transcript.txt`, `topics.jsonl` | Runtime output of the dashboard (recreated per lecture) |
| `.venv/` | Local virtual environment (not tracked) |
| `requirements.txt` | Direct dependencies |
| `requirements.lock.txt` | Exact versions of the environment this project was developed in |
| `Makefile` | Thin wrappers around the commands below |

Generated and large artefacts are git-ignored: `.venv/`, the dataset
(`images/`, `labels/`), `runs/` (~1.3 GB), model weights (`*.pt`) and the
runtime files. A clone contains the code plus `data.yaml`, but no data or
weights — see [Dataset](#dataset) for how to rebuild both.

## Requirements

* Linux with a working microphone and access to an IP-webcam stream
* Python **3.14** (the lock file was generated with 3.14.10; 3.11+ will
  probably work but is untested)
* Optional NVIDIA GPU. All three workers fall back to CPU when
  `torch.cuda.is_available()` is false — training and Whisper are then much
  slower.

Recorded environment: `torch 2.15.0`, `ultralytics 8.4.231`,
`streamlit 1.68.0`, `transformers 5.27.0`, `openai-whisper 20250625`,
`silero-vad 6.3`, `opencv-python 5.1.0.95`, CUDA 13 wheels.

## Setup

```bash
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt   # exact, reproducible
# or, if you only need the top-level dependencies:
.venv/bin/pip install -r requirements.txt

# or simply
make install          # top-level requirements.txt
make install-lock     # exact recorded versions
```

A camera and microphone are only needed to run the dashboard, not to train
or evaluate.

## Reproduce from scratch

End-to-end recipe for rebuilding the project on another machine. Step 1 and
the checks in step 3 need the saved archive (dataset and weights are not in
git — see [Saving or moving this project](#saving-or-moving-this-project)).

1. **Restore the project tree.** Unpack the [archive](https://drive.google.com/drive/folders/184rLX-vJ7AZeGKVl6H4x6miz0L_0OlR3?usp=sharing) (or clone the repo and
   restore the data archive next to it) so the layout matches the table
   above. Keep `data.yaml`, `images/`, `labels/`, `models/best.pt` and
   `yolo26s.pt` in the same project root.

2. **Create the environment.**
   ```bash
   cd combined-test-augment
   python3.14 -m venv .venv
   .venv/bin/pip install -r requirements.lock.txt      # exact versions
   # or: make install-lock
   ```

3. **Verify dataset and weights.**
   ```bash
   sha256sum -c dataset.sha256 --quiet   # 1530 files; no output = OK
   ls -lh models/best.pt yolo26s.pt      # both must exist
   ```
   Starting from an unsplit export instead (180 train originals + 45 val
   images, no `images/test`, no `_aug*` files)? Rebuild the split first:
   ```bash
   make test-split   # 45 val -> 30 val + 15 test (deterministic)
   make augment      # 180 originals -> 720 train images/labels (seeded)
   ```
   Freshly augmented images are functionally equivalent but will not match
   the SHA-256 values of the archived ones (the archived augmentations
   predate seeding).

4. **Rebuild the checkpoint — only if `models/best.pt` is missing.**
   ```bash
   make train        # 150 epochs, seed 0, copies best weights to models/best.pt
   ```

5. **Verify the pipeline.**
   ```bash
   make test
   ```
   Reference for this dataset and checkpoint: mAP50 0.706, mAP50-95 0.597
   over 15 test images. Small differences between GPUs and CUDA versions are
   expected.

6. **Run the dashboard.**
   ```bash
   CAMERA_URL=http://<camera-ip>:8080 make app
   # open http://localhost:8501 and press Start Lecture
   ```

What cannot be replayed from this repository alone: the original merge of
raw sources into `images/`/`labels/` (`merge_datasets.py` is not included)
and anything that depends on the original camera or microphone. The
dataset, split, augmentation, training recipe, evaluation and app are
reproducible.

## Running the dashboard

```bash
make app
# equivalent to: .venv/bin/python -m streamlit run app.py
```

Open <http://localhost:8501> and press **Start Lecture**. The app spawns
`inference.py`, `transcribe.py` and `summarize.py` with the virtualenv
interpreter, deletes any previous `snapshot.jpg`, `transcript.txt`,
`topics.jsonl` and `snapshots/`, then streams their output:

* **Classroom Feed** — annotated frame refreshed at ~10 fps
  (`SAVE_INTERVAL = 0.1`)
* **Live Transcription** — append-only transcript, 5 s chunks
* **Lecture Topics** — searchable table of topic + thumbnail, generated
  every `SUMMARY_INTERVAL = 30` s

**Stop Lecture** terminates all workers. Closing the app also calls
`atexit` cleanup. To wipe leftovers manually: `make clean-runtime`.

### Configuration

All settings live in `config.py` and can be overridden without editing code.
Defaults in parentheses:

| Variable | Default | Meaning |
| --- | --- | --- |
| `CAMERA_URL` | `http://100.110.33.38:8080` | Base URL of an IP-Webcam style app |
| `YOLO_MODEL` | `models/best.pt` (falls back to the legacy run below) | Checkpoint used by `inference.py` and `test.py` |
| `WHISPER_MODEL` | `base` | openai-whisper model name (`tiny`, `base`, `small`, …) |
| `LANGUAGE` | `en` | Transcription language hint |
| `TITLE_MODEL` | `google/flan-t5-base` | Hugging Face model used by `summarize.py` |
| `SNAPSHOT_DIR` | `snapshots/` | Timestamped frames, one every `SNAPSHOT_INTERVAL` (5 s) |
| `SUMMARY_INTERVAL` | `30` | Topic cadence in seconds |
| `SNAPSHOT`, `TRANSCRIPT`, `TOPICS` | project root | Runtime output files |

Example for a different camera without touching `config.py`:

```bash
CAMERA_URL=http://192.168.1.50:8080 make app
```

Relative paths are resolved from the directory the process is started in
(`make` runs from the project root).

## Dataset

> The dataset is intentionally **not committed** — it is large and
> machine-local. `data.yaml`, the split script and the augmentation script
> are in the repository, so the layout below is reproducible.

`data.yaml`:

```yaml
train: images/train
val: images/val
test: images/test
names: {0: person, 1: sleeping, 2: using_phone,
        3: studying, 4: standing, 5: talking}
```

Current contents:

| Split | Images | Labels | Notes |
| --- | --- | --- | --- |
| train | 720 | 720 | 180 originals + 3 augmented copies each |
| val | 30 | 30 | held-out frames |
| test | 15 | 15 | carved out of the original 45-image validation set |

Details:

* Labels are standard YOLO `.txt` files, one `class x y w h` row per box
  (normalised coordinates).
* `scripts/make_test_split.py` (or `make test-split`) moves every third
  validation pair into `images/test`/`labels/test`. It is deterministic and
  refuses to run a second time while test data exists. With the original
  validation set this leaves 30 val / 15 test images.
* `augment.py` (`make augment`) applies horizontal flip, ±5° rotation,
  affine translate/scale/shear, brightness/contrast and HSV jitter, keeping
  only boxes with ≥30 % visibility. It is seeded (`seed=0`) and idempotent:
  existing `_aug*` files are skipped, so re-running does not duplicate data.
* `labels/*.cache` files are Ultralytics caches; they are deleted
  automatically when the split changes and can be removed at any time.
* `dataset.sha256` lists every image and label with its SHA-256. Verify a
  restored copy with:
  ```bash
  sha256sum -c dataset.sha256 --quiet   # no output + exit 0 means OK
  ```
  Regenerate after intentional data changes with:
  ```bash
  find images labels -type f ! -name '*.cache' | sort | xargs sha256sum > dataset.sha256
  ```
* **Limitation:** no frame in the validation set contains class `1`
  (`sleeping`), so that class is absent from val/test. Per-class metrics for
  it are reported as `n/a`.
* **Limitation:** `data.yaml` used to be generated by a `merge_datasets.py`
  that is not part of this repository, so the original merge from raw
  sources cannot be replayed. `images/` + `labels/` (or your own export in
  the same layout) are the input of record; the train/val/test split and
  augmentation steps *are* reproducible.

## Training

```bash
make augment     # only needed when the original training images change
make train       # fine-tunes yolo26s.pt on data.yaml
```

`train.py` settings (mirrored in `runs/.../args.yaml`): 150 epochs,
`imgsz=640`, `batch=8`, AdamW with `lr0=0.001`, `patience=30`, `workers=0`,
seed 0 / deterministic, run name `classroom_detection`. The recorded run
early-stopped at epoch 96.

Results are written to `runs/detect/classroom_detection*`; when a name
already exists Ultralytics appends `-2`, `-3`, …. After training, the best
checkpoint is copied to the stable path `models/best.pt`, which is what
`config.py` and therefore `inference.py`/`test.py` use by default. If
`models/best.pt` is missing, config falls back to the older checkpoint at
`runs/detect/runs/detect/yolo26s_classroom_augmented/weights/best.pt`.

Notes:

* The scripts are independent of the working directory (paths are derived
  from the repository root), but `make` targets assume the root anyway.
* `yolo26s.pt` is the pretrained starting point, not a trained model.
* Training needs the GPU memory for batch 8 at 640 px, or a lot of patience
  on CPU.

## Evaluation

```bash
make test
```

`test.py` loads `models/best.pt` and validates on `split="test"` with
`conf=0.001`, `iou=0.6`, `max_det=300`, writing plots and
`predictions.json` to `runs/detect/yolo26s_classroom_test*`. It prints
mAP50, mAP50-95, precision, recall and per-class AP (classes without
instances are labelled `n/a`).

Reference run on the 15-image split created by `make test-split`:

| Metric | Value |
| --- | --- |
| mAP50 | 0.706 |
| mAP50-95 | 0.597 |
| Precision | 0.845 |
| Recall | 0.660 |

These numbers are illustrative: the test images are a subset of the
original validation set, and train/val/test frames come from the same
source sequences, so the split is not free of near-duplicate frames.

## Reproducibility notes

What is pinned or recorded:

* Exact package versions in `requirements.lock.txt` (`make lock`
  regenerates it).
* Deterministic dataset split (`scripts/make_test_split.py`) and seeded
  augmentation (`augment.py`, `seed=0`).
* A SHA-256 manifest of the dataset (`dataset.sha256`) for verifying a
  restored or transferred copy.
* Training hyperparameters and the base checkpoint
  (`yolo26s.pt`, `seed=0`, `deterministic=true`) in `train.py` and in
  `runs/.../args.yaml`.
* A stable checkpoint path (`models/best.pt`) that both training and
  inference agree on.
* Per-run metrics (`results.csv`, `results.png`, confusion matrix, PR
  curves) under `runs/` (ignored by git for size).

What is *not* fully reproducible:

* The dataset merge that produced `images/`/`labels/` (missing script and
  original source data). The dataset itself is not in git.
* Hardware-dependent numerics: different GPUs/CUDA versions, cuDNN kernels
  and CPU threading can shift metrics slightly even with seeds fixed.
* The recorded environment is Linux + Python 3.14 + CUDA 13 wheels; the
  lock file contains platform-specific `nvidia-*` packages and will not
  install as-is on macOS or on older Python versions. On another platform,
  use `requirements.txt` and freeze your own lock file.

## Saving or moving this project

The dataset and model weights are git-ignored, so **a `git push` or a fresh
clone is not a backup**. Save them together with the code.

| Item | Size | Needed for |
| --- | --- | --- |
| Code, `data.yaml`, `dataset.sha256`, `requirements*.txt`, `Makefile` | < 1 MB | everything |
| `images/`, `labels/` | ~76 MB | retraining, evaluation, checksum |
| `models/best.pt` | 20 MB | inference without retraining |
| `yolo26s.pt` | 20 MB | retraining from the same base checkpoint |
| `runs/**/args.yaml`, `results.csv`, `results.png`, plots | a few MB | provenance |
| `runs/**/weights/epoch*.pt` | ~1 GB | resuming or archiving every epoch |
| `snapshots/`, `snapshot.jpg`, `transcript.txt`, `topics.jsonl` | ~29 MB | lecture recordings, if wanted |
| `.venv/` | 7.3 GB | nothing — rebuild with `make install-lock` |

### Option A — one archive (recommended before wiping)

Run from the parent directory so the project folder name is preserved:

```bash
cd /home/abhi_q3a7r8/Downloads

# Slim: code + dataset + weights + run metadata, no .venv and no epoch
# checkpoints (~370 MB, ~20 s)
tar -czf classroom-monitor-$(date +%F).tar.gz \
  --exclude='combined-test-augment/.venv' \
  --exclude='combined-test-augment/__pycache__' \
  --exclude='combined-test-augment/scripts/__pycache__' \
  --exclude='*.cache' \
  --exclude='combined-test-augment/snapshot.jpg' \
  --exclude='combined-test-augment/snapshot_temp.jpg' \
  --exclude='combined-test-augment/snapshots' \
  --exclude='combined-test-augment/transcript.txt' \
  --exclude='combined-test-augment/topics.jsonl' \
  --exclude='*/weights/epoch*.pt' \
  combined-test-augment
```

Use this variant instead to keep every epoch checkpoint and lecture
snapshot (~1.3 GB, ~55 s):

```bash
tar -czf classroom-monitor-full-$(date +%F).tar.gz \
  --exclude='combined-test-augment/.venv' \
  --exclude='combined-test-augment/__pycache__' \
  --exclude='combined-test-augment/scripts/__pycache__' \
  --exclude='*.cache' \
  combined-test-augment
```

Verify the archive, record its checksum, and copy it **off this machine**
(external disk, NAS or cloud):

```bash
tar -tzf classroom-monitor-*.tar.gz > /dev/null && echo "archive readable"
sha256sum classroom-monitor-*.tar.gz > classroom-monitor-$(date +%F).tar.gz.sha256
cp classroom-monitor-*.tar.gz* /media/$USER/<drive>/backups/
```

### Option B — git for code, archive for data

```bash
cd /home/abhi_q3a7r8/Downloads/combined-test-augment
git init
git add .
git commit -m "Classroom monitoring: dashboard, training and reproduction scripts"
git remote add origin git@github.com:<user>/<private-repo>.git
git push -u origin main
```

`images/`, `labels/`, `runs/` and `*.pt` stay out of git by design
(`.gitignore`). Archive the data separately:

```bash
tar -czf dataset-and-weights-$(date +%F).tar.gz \
  images labels models/best.pt yolo26s.pt dataset.sha256
```

### Restoring after the wipe

```bash
cd ~/Downloads
tar -xzf classroom-monitor-YYYY-MM-DD.tar.gz
cd combined-test-augment
sha256sum -c dataset.sha256 --quiet   # no output = dataset intact
make install-lock
make test                             # sanity check against known metrics
CAMERA_URL=http://<camera-ip>:8080 make app
```

No absolute paths are baked into the code (everything derives from the
project root), and `.venv` is rebuilt from `requirements.lock.txt`.

## Known issues / gotchas

1. **Fixed output filenames.** `transcript.txt` and `topics.jsonl` are
   append-only within a lecture, and `snapshot.jpg` is rewritten several
   times per second. Pressing Start deletes all of them plus `snapshots/`,
   so archive anything you need first.
2. **Disk growth.** `snapshots/` accumulates one JPEG every 5 s (~29 MB for
   a short session) and is only cleared on the next Start.
3. **Silent GPU fallback.** Device selection is automatic; check the
   worker's terminal output if inference seems slow.
4. **Streamlit version.** `app.py` uses `width="stretch"` and `st.fragment`,
   which need Streamlit ≥ 1.53.
5. **Audio permissions.** `transcribe.py` uses the system default input
   device; there is no device picker.
6. **Tiny test set.** 15 images, missing the rare `sleeping` class; treat the
   metrics as a smoke test rather than a benchmark.
