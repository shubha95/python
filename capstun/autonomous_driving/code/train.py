r"""
Step 2b - Train a YOLO vehicle detector on your GPU.

Why YOLO: it is a CNN that predicts the vehicle type AND its bounding box in one pass,
so it is fast and accurate. We start from weights pre-trained on the COCO dataset
(transfer learning), so training takes hours instead of days.

Why the nano model + batch 8: your RTX 2050 has 4 GB of GPU memory. Bigger models or
batches would run out of memory.

Run from the project folder:
    python code\train.py
"""
from pathlib import Path
from ultralytics import YOLO

PROJECT = Path(__file__).resolve().parent.parent

if __name__ == "__main__":          # needed on Windows because data loading uses multiple processes
    model = YOLO("yolo11n.pt")      # n = nano, the smallest model; downloads automatically the first time
    model.train(
        data=str(PROJECT / "data" / "vehicles" / "data.yaml"),
        epochs=50,                  # passes over the training set
        imgsz=640,                  # images are resized to 640 px
        batch=8,                    # images per step; lower to 4 if you get "CUDA out of memory"
        workers=2,                  # CPU processes that load images
        patience=10,                # stop early if validation stops improving for 10 epochs
        project=str(PROJECT / "models"),
        name="vehicles_yolo11n",
        device=0,                   # 0 = your GPU
        amp=True,                   # mixed precision: faster and uses less memory
    )
