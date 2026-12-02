"""
Module 2 (last step): draw the YOLO boxes on 6 random training images
to check the labels sit on the vehicles.

Run from the autonomous_driving folder:
    python check_boxes.py
It saves check_boxes.png in the same folder. Open it to look.
"""
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import yaml

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
names = yaml.safe_load((DATA / "data.yaml").read_text())["names"]

images = sorted((DATA / "images" / "train").glob("*.jpg"))
random.seed(0)
sample = random.sample(images, 6)

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, img_path in zip(axes.flat, sample):
    img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    label_path = DATA / "labels" / "train" / f"{img_path.stem}.txt"
    for line in label_path.read_text().split("\n"):
        if not line.strip():
            continue
        cls, xc, yc, bw, bh = line.split()
        xc, yc, bw, bh = float(xc) * w, float(yc) * h, float(bw) * w, float(bh) * h
        x1, y1 = int(xc - bw / 2), int(yc - bh / 2)
        x2, y2 = int(xc + bw / 2), int(yc + bh / 2)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 1)
        cv2.putText(img, names[int(cls)], (x1, max(y1 - 3, 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
    ax.imshow(img)
    ax.set_title(img_path.name)
    ax.axis("off")

plt.tight_layout()
plt.savefig(ROOT / "check_boxes.png", dpi=120)
print(f"Saved {ROOT / 'check_boxes.png'}")
