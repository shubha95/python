"""
Module 3: train YOLOv8 on your vehicle dataset using the Mac GPU (mps).

Run from the autonomous_driving folder:
    python train.py          # quick test: 3 epochs
    python train.py full     # real training: 50 epochs
Results are saved in models/<name>/ (best model: models/<name>/weights/best.pt)
"""
import sys
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
full = len(sys.argv) > 1 and sys.argv[1] == "full"

model = YOLO("yolov8n.pt")  # small pretrained model, downloads automatically the first time
model.train(
    data=str(ROOT / "data" / "data.yaml"),
    epochs=50 if full else 50,
    imgsz=640,
    batch=16,          # lower to 8 if you get a memory error
    device="mps",      # Mac GPU
    workers=4,
    patience=10,       # stop early if val results stop improving for 10 epochs
    project=str(ROOT / "models"),
    name="final" if full else "test_run",
    exist_ok=True,
)
print("Training finished. Best model:",
      ROOT / "models" / ("final" if full else "test_run") / "weights" / "best.pt")
