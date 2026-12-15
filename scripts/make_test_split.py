"""Create a deterministic test split from the current validation set.

Ultralytics' `test.py` validates on `split="test"`, so the dataset must
contain `images/test` / `labels/test`. This script moves every third
(alphabetically sorted) validation pair there, leaving the rest as
validation data.

The split is deterministic: running it on the same validation set always
selects the same files. It refuses to run when test data already exists, so
it can never move files twice.

Usage:
    python scripts/make_test_split.py [--dry-run]
"""

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
EVERY = 3  # one out of every three validation pairs becomes test data


def label_path(image_path: Path) -> Path:
    split = image_path.parent.name  # "val"
    return BASE / "labels" / split / f"{image_path.stem}.txt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="show what would be moved without touching the filesystem",
    )
    args = parser.parse_args()

    image_dir = BASE / "images" / "val"
    test_image_dir = BASE / "images" / "test"
    test_label_dir = BASE / "labels" / "test"

    if not image_dir.exists():
        print(f"Validation images not found: {image_dir}", file=sys.stderr)
        return 1

    if test_image_dir.exists() and any(test_image_dir.iterdir()):
        print(
            f"Test split already exists ({test_image_dir} is not empty). "
            "Remove it first if you really want to re-split.",
            file=sys.stderr,
        )
        return 1

    images = sorted(
        path
        for path in image_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    pairs = []
    missing_labels = []

    for image in images:
        label = label_path(image)
        if label.exists():
            pairs.append((image, label))
        else:
            missing_labels.append(image)

    if missing_labels:
        print(
            f"Skipping {len(missing_labels)} image(s) without labels, "
            f"e.g. {Path(missing_labels[0]).name}",
            file=sys.stderr,
        )

    selected = [pair for index, pair in enumerate(pairs) if index % EVERY == 0]

    if not selected:
        print("Nothing to move; validation set is too small.", file=sys.stderr)
        return 1

    if len(pairs) - len(selected) < 1:
        print("Refusing to empty the validation set.", file=sys.stderr)
        return 1

    classes = Counter()

    for image, label in selected:
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) == 5:
                classes[fields[0]] += 1

    print(f"Validation pairs : {len(pairs)}")
    print(f"Moving to test   : {len(selected)}")
    print(f"Remaining val    : {len(pairs) - len(selected)}")
    print(f"Class instances in test: {dict(sorted(classes.items()))}")

    if args.dry_run:
        for image, _ in selected:
            print(f"  would move {image.name}")
        return 0

    test_image_dir.mkdir(parents=True, exist_ok=True)
    test_label_dir.mkdir(parents=True, exist_ok=True)

    for image, label in selected:
        shutil.move(str(image), test_image_dir / image.name)
        shutil.move(str(label), test_label_dir / label.name)

    # Caches are keyed on the file list and are cheap to rebuild.
    for cache in (BASE / "labels").glob("*.cache"):
        cache.unlink()

    print(f"Moved {len(selected)} image/label pairs to {test_image_dir.parent}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
