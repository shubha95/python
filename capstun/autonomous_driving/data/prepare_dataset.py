"""
Module 2: Prepare the dataset for YOLOv8.

What this script does:
  1. Reads data/raw/labels.csv  (image_id, class, x1, y1, x2, y2 in pixels)
  2. Keeps only the rows whose image exists in data/raw/images/
  3. Converts each box to YOLO format (class_id x_center y_center width height, 0-1)
  4. Splits the images 70% train / 20% val / 10% test
  5. Copies images + writes label .txt files into data/images/* and data/labels/*
  6. Writes data/data.yaml for training

Run it from the autonomous_driving folder:
    python prepare_dataset.py
"""

import shutil
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
RAW_IMAGES = ROOT / "data" / "raw" / "images"
LABELS_CSV = ROOT / "data" / "raw" / "labels.csv"
OUT = ROOT / "data"

# The 11 classes in labels.csv. Their position in this list is the YOLO class id.
CLASSES = [
    "articulated_truck",
    "bicycle",
    "bus",
    "car",
    "motorcycle",
    "motorized_vehicle",
    "non-motorized_vehicle",
    "pedestrian",
    "pickup_truck",
    "single_unit_truck",
    "work_van",
]
CLASS_TO_ID = {name: i for i, name in enumerate(CLASSES)}

# ---------- 1. Read the CSV ----------
df = pd.read_csv(
    LABELS_CSV,
    header=None,
    names=["image_id", "label", "x1", "y1", "x2", "y2"],
    dtype={"image_id": str},  # keep leading zeros like 00000000
)
print(f"Rows in labels.csv: {len(df):,}")

# ---------- 2. Keep only images we actually have ----------
available = {p.stem for p in RAW_IMAGES.glob("*.jpg")}
df = df[df["image_id"].isin(available)].copy()
print(f"Images in folder: {len(available):,}")
print(f"Boxes that belong to these images: {len(df):,}")

unknown = set(df["label"]) - set(CLASSES)
if unknown:
    print(f"Warning: skipping unknown classes {unknown}")
    df = df[df["label"].isin(CLASSES)]

print("\nBoxes per class:")
print(df["label"].value_counts().to_string())

# ---------- 3. Split by IMAGE (not by box) ----------
image_ids = sorted(df["image_id"].unique())
train_ids, temp_ids = train_test_split(image_ids, test_size=0.30, random_state=42)
val_ids, test_ids = train_test_split(temp_ids, test_size=1 / 3, random_state=42)
splits = {"train": train_ids, "val": val_ids, "test": test_ids}
print(f"\nSplit -> train {len(train_ids)}, val {len(val_ids)}, test {len(test_ids)} images")

# ---------- 4. Write images and YOLO label files ----------
groups = df.groupby("image_id")
skipped_boxes = 0

for split, ids in splits.items():
    img_dir = OUT / "images" / split
    lbl_dir = OUT / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    for image_id in tqdm(ids, desc=split):
        src = RAW_IMAGES / f"{image_id}.jpg"
        with Image.open(src) as im:
            w, h = im.size

        lines = []
        for _, r in groups.get_group(image_id).iterrows():
            # keep the box inside the image
            x1, x2 = max(0, r.x1), min(w, r.x2)
            y1, y2 = max(0, r.y1), min(h, r.y2)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 1 or bh <= 1:
                skipped_boxes += 1
                continue
            xc = (x1 + bw / 2) / w
            yc = (y1 + bh / 2) / h
            lines.append(
                f"{CLASS_TO_ID[r.label]} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}"
            )

        shutil.copy2(src, img_dir / src.name)
        (lbl_dir / f"{image_id}.txt").write_text("\n".join(lines) + "\n")

print(f"\nSkipped {skipped_boxes} broken/tiny boxes")

# ---------- 5. Write data.yaml ----------
yaml_lines = [
    f"path: {OUT}",
    "train: images/train",
    "val: images/val",
    "test: images/test",
    "names:",
] + [f"  {i}: {name}" for i, name in enumerate(CLASSES)]
(OUT / "data.yaml").write_text("\n".join(yaml_lines) + "\n")
print(f"Wrote {OUT / 'data.yaml'}")
print("Done! Next: check a few images with boxes, then go to Module 3.")
