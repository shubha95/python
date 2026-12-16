r"""
Step 2a - Prepare the vehicle dataset for YOLO training.

What this script does:
  1. Reads labels.csv (one row per box: image_id, class, xmin, ymin, xmax, ymax).
  2. Reads each image straight out of Images.zip (no separate unzip step).
  3. Splits the images into train / val / test (80% / 10% / 10%).
  4. Converts every box to YOLO format and writes one .txt label file per image.
  5. Writes data.yaml, the file that tells YOLO where the data is and what the classes are.

Run it from the project folder:
    python code\prepare_data.py
"""
import random
import zipfile
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

# ---------- settings ----------
PROJECT = Path(__file__).resolve().parent.parent   # the project folder
RAW = PROJECT / "data" / "raw"
OUT = PROJECT / "data" / "vehicles"                  # YOLO dataset goes here
SPLITS = {"train": 0.8, "val": 0.1, "test": 0.1}
SEED = 42                                            # fixed seed = same split every run

# ---------- 1. read the labels ----------
# The CSV has no header row, so we give the columns names ourselves.
cols = ["image_id", "label", "xmin", "ymin", "xmax", "ymax"]
df = pd.read_csv(RAW / "labels.csv", header=None, names=cols)
df["label"] = df["label"].str.strip()
classes = sorted(df["label"].unique())               # e.g. ['articulated_truck', 'bicycle', ...]
class_id = {name: i for i, name in enumerate(classes)}
print(f"{len(df):,} boxes in labels.csv, {len(classes)} classes: {classes}")

# ---------- 2. match labels to images that exist in the zip ----------
zf = zipfile.ZipFile(RAW / "Images.zip")
images_in_zip = {int(Path(n).stem): n for n in zf.namelist() if n.lower().endswith(".jpg")}
df = df[df["image_id"].isin(images_in_zip)]
boxes_by_image = dict(tuple(df.groupby("image_id")))
image_ids = sorted(images_in_zip)
print(f"{len(image_ids):,} images in zip, {len(boxes_by_image):,} of them have boxes "
      f"({len(df):,} boxes used)")

# ---------- 3. split train / val / test ----------
random.Random(SEED).shuffle(image_ids)
n = len(image_ids)
n_train = int(n * SPLITS["train"])
n_val = int(n * SPLITS["val"])
split_of = {}
for i, img_id in enumerate(image_ids):
    split_of[img_id] = "train" if i < n_train else "val" if i < n_train + n_val else "test"

for s in SPLITS:
    (OUT / "images" / s).mkdir(parents=True, exist_ok=True)
    (OUT / "labels" / s).mkdir(parents=True, exist_ok=True)

# ---------- 4. extract images + write YOLO label files ----------
# YOLO format per line: class_id x_center y_center width height  (all 0-1, relative to image size)
counts = Counter()
skipped = 0
for k, img_id in enumerate(image_ids, 1):
    split = split_of[img_id]
    name = f"{img_id:08d}"
    img_path = OUT / "images" / split / f"{name}.jpg"
    with zf.open(images_in_zip[img_id]) as src:
        data = src.read()
    img_path.write_bytes(data)
    with Image.open(img_path) as im:
        W, H = im.size

    lines = []
    for r in boxes_by_image.get(img_id, pd.DataFrame(columns=cols)).itertuples():
        x1, y1 = max(0, r.xmin), max(0, r.ymin)          # clip boxes to the image
        x2, y2 = min(W, r.xmax), min(H, r.ymax)
        if x2 <= x1 or y2 <= y1:                         # broken box -> skip
            skipped += 1
            continue
        xc, yc = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        bw, bh = (x2 - x1) / W, (y2 - y1) / H
        lines.append(f"{class_id[r.label]} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        counts[(split, r.label)] += 1
    (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))

    if k % 500 == 0 or k == n:
        print(f"  processed {k}/{n} images")

# ---------- 5. write data.yaml ----------
cfg = {
    "path": str(OUT),
    "train": "images/train",
    "val": "images/val",
    "test": "images/test",
    "names": {i: c for i, c in enumerate(classes)},
}
with open(OUT / "data.yaml", "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)

# ---------- summary ----------
print(f"\nSkipped {skipped} broken boxes.")
print("Images per split:", Counter(split_of.values()))
summary = pd.Series(counts).unstack(0).fillna(0).astype(int)
print("\nBoxes per class and split:\n", summary.to_string())
print(f"\nDone. Dataset config written to {OUT / 'data.yaml'}")
