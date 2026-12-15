
import cv2
import albumentations as A

from config import BASE

# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_DIR = BASE / "images/train"
LABEL_DIR = BASE / "labels/train"

AUGMENTATIONS_PER_IMAGE = 3

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# ==========================================
# VALIDATE DIRECTORIES
# ==========================================

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

if not LABEL_DIR.exists():
    raise FileNotFoundError(f"Label directory not found: {LABEL_DIR}")

# ==========================================
# AUGMENTATION PIPELINE
# ==========================================

transform = A.Compose(
    [
        A.HorizontalFlip(p=0.5),

        A.Rotate(
            limit=5,
            p=0.5
        ),

        A.Affine(
            translate_percent=(-0.08, 0.08),
            scale=(0.8, 1.2),
            shear=(-2, 2),
            p=0.6
        ),

        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),

        A.HueSaturationValue(
            hue_shift_limit=8,
            sat_shift_limit=20,
            val_shift_limit=20,
            p=0.4
        ),
    ],

    bbox_params=A.BboxParams(
        format="yolo",
        label_fields=["class_labels"],
        min_visibility=0.3,
        clip=True,
        filter_invalid_bboxes=True
    ),

    # Deterministic output for a given image list
    seed=0
)

# ==========================================
# FIND ORIGINAL IMAGES ONLY
# ==========================================

image_files = sorted([
    p for p in IMAGE_DIR.iterdir()
    if p.is_file()
    and p.suffix.lower() in EXTENSIONS
    and "_aug" not in p.stem
])

print(f"Found {len(image_files)} original images")

# ==========================================
# AUGMENTATION
# ==========================================

generated = 0
skipped = 0

for image_path in image_files:

    label_path = LABEL_DIR / f"{image_path.stem}.txt"

    if not label_path.exists():
        print(f"Skipping missing label: {image_path.name}")
        skipped += 1
        continue

    # Read image
    image = cv2.imread(str(image_path))

    if image is None:
        print(f"Could not read: {image_path.name}")
        skipped += 1
        continue

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Read YOLO annotations
    boxes = []
    class_labels = []

    with open(label_path, "r") as f:

        for line in f:

            values = line.strip().split()

            if len(values) != 5:
                continue

            try:
                cls = int(float(values[0]))
                x, y, w, h = map(float, values[1:])

                # Validate original YOLO annotations
                if not (0 <= x <= 1 and 0 <= y <= 1):
                    continue

                if not (0 < w <= 1 and 0 < h <= 1):
                    continue

                boxes.append([x, y, w, h])
                class_labels.append(cls)

            except ValueError:
                continue

    if not boxes:
        print(f"Skipping empty/invalid labels: {image_path.name}")
        skipped += 1
        continue

    # Generate augmented copies
    for i in range(1, AUGMENTATIONS_PER_IMAGE + 1):

        result = transform(
            image=image,
            bboxes=boxes,
            class_labels=class_labels
        )

        # Skip if all bounding boxes were removed
        if not result["bboxes"]:
            print(f"Skipped empty augmentation: {image_path.name}")
            continue

        output_stem = f"{image_path.stem}_aug{i}"

        output_image = IMAGE_DIR / f"{output_stem}.jpg"
        output_label = LABEL_DIR / f"{output_stem}.txt"

        # Avoid overwriting existing files
        if output_image.exists() or output_label.exists():
            print(f"Already exists, skipping: {output_stem}")
            continue

        # Save image
        augmented_image = cv2.cvtColor(
            result["image"],
            cv2.COLOR_RGB2BGR
        )

        success = cv2.imwrite(
            str(output_image),
            augmented_image
        )

        if not success:
            print(f"Failed to save: {output_image}")
            continue

        # Save corresponding YOLO annotations
        with open(output_label, "w") as f:

            for cls, box in zip(
                result["class_labels"],
                result["bboxes"]
            ):

                x, y, w, h = box

                # Ensure coordinates remain valid
                x = max(0.0, min(1.0, x))
                y = max(0.0, min(1.0, y))
                w = max(0.0, min(1.0, w))
                h = max(0.0, min(1.0, h))

                f.write(
                    f"{int(cls)} "
                    f"{x:.6f} {y:.6f} "
                    f"{w:.6f} {h:.6f}\n"
                )

        generated += 1

    print(f"Processed: {image_path.name}")

# ==========================================
# SUMMARY
# ==========================================

print("\n========== AUGMENTATION COMPLETE ==========")
print(f"Original images found : {len(image_files)}")
print(f"Augmented images made : {generated}")
print(f"Skipped images        : {skipped}")
print(f"Augmented images saved: {IMAGE_DIR}")
print(f"Augmented labels saved: {LABEL_DIR}")
print("===========================================")
