# Vehicle Detection (YOLO11n) + Web App

Detects 11 vehicle classes in road photos (car, bus, pickup_truck, articulated_truck, single_unit_truck,
work_van, motorcycle, bicycle, motorized_vehicle, non-motorized_vehicle, pedestrian).
Test result: **mAP@0.5 = 0.65** on 564 unseen test images.

## Run the web app on another machine

1. Install Python 3.10 or newer.
2. Get the project (clone the repo, or copy this folder). It must contain the model file:
   `models/final_vehicle_detector.pt` (or `models/vehicles_yolo11n/weights/best.pt`).
3. In this folder:

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows   (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The browser opens at http://localhost:8501. Upload one or more photos, move the confidence slider if needed,
and you get the annotated image, a count per vehicle type, a table of every detection, and download buttons.

- **No GPU needed.** The app uses an NVIDIA GPU if PyTorch can see one, otherwise the CPU (about a second per image).
- **For an NVIDIA GPU**, install the CUDA build of PyTorch before `pip install -r requirements.txt`
  (see the comment in `requirements.txt`).
- **Open it from another device on the same Wi-Fi:** `streamlit run app.py --server.address 0.0.0.0`,
  then browse to `http://<this-computer-ip>:8501`.
- **Different weights:** upload a `.pt` file in the sidebar.

## Folder layout

| Path | What it is |
|---|---|
| `app.py` | the web app |
| `models/final_vehicle_detector.pt` | trained model used by the app |
| `models/vehicles_yolo11n/` | training run: `results.csv`, curves, `weights/best.pt` |
| `notebooks/part1_vehicle_detection.ipynb` | Part 1: data prep, training, evaluation, inference |
| `notebooks/part2_tesla_eda.ipynb` | Part 2: Tesla accident data analysis |
| `code/` | the same pipeline as plain scripts (`prepare_data.py`, `train.py`) |
| `outputs/` | charts, evaluation images, predictions, summary JSON |
| `data/` | not in git (large). `data/raw/` holds the original images and CSV files |

## Retrain

Open `notebooks/part1_vehicle_detection.ipynb`, put the dataset in `data/raw/`, and run the cells in order
(a GPU makes training take about an hour; set `DEVICE` to `"cpu"` if you have none).


## run the project

cd capstun/autonomous_driving

streamlit run app.py