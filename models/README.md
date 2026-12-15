# models/

Canonical location for trained checkpoints.

`train.py` copies the best weights of every run to `models/best.pt`, and
`config.py` looks there first (`YOLO_MODEL`). If the file is absent it falls
back to the older training output under
`runs/detect/runs/detect/yolo26s_classroom_augmented/weights/best.pt`.

Weights are large binaries and are git-ignored (`*.pt`); they are not part
of the repository. Re-create them with:

```bash
make train
```
