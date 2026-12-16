"""Vehicle detection web app (YOLO11).

Choose a model, then upload road photos, pick a sample, or use the camera. The model draws boxes, names each
vehicle, counts every type and shows how well it performed on the test set.

Run from this folder:  streamlit run app.py
"""
import hashlib
import time
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

HERE = Path(__file__).resolve().parent
MODELS_DIR = HERE / "models"
FALLBACK_WEIGHTS = MODELS_DIR / "final_vehicle_detector.pt"

# Test-set scores (564 images the models never saw), measured with the notebook / val() on split="test".
MODEL_INFO = {
    "YOLO11s": dict(
        run="vehicles_yolo11s", params="9.5 M", ms=12.8,
        blurb="Most accurate. Best choice for the demo.",
        test={"mAP@0.5": 0.676, "mAP@0.5:0.95": 0.512, "Precision": 0.662, "Recall": 0.670},
        ap={"articulated_truck": 0.912, "bicycle": 0.592, "bus": 0.955, "car": 0.926, "motorcycle": 0.867,
            "motorized_vehicle": 0.463, "non-motorized_vehicle": 0.109, "pedestrian": 0.554,
            "pickup_truck": 0.885, "single_unit_truck": 0.574, "work_van": 0.603},
    ),
    "YOLO11n": dict(
        run="vehicles_yolo11n", params="2.6 M", ms=5.5,
        blurb="Fastest and smallest. Slightly less accurate.",
        test={"mAP@0.5": 0.650, "mAP@0.5:0.95": 0.488, "Precision": 0.629, "Recall": 0.626},
        ap={"articulated_truck": 0.891, "bicycle": 0.668, "bus": 0.938, "car": 0.914, "motorcycle": 0.868,
            "motorized_vehicle": 0.444, "non-motorized_vehicle": 0.049, "pedestrian": 0.485,
            "pickup_truck": 0.858, "single_unit_truck": 0.430, "work_van": 0.608},
    ),
}
SAMPLES = HERE / "samples"
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]

st.set_page_config(page_title="Vehicle detector", page_icon=":material/directions_car:", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_resource(show_spinner="Loading model...", max_entries=3)
def load_model(path: str):
    import torch
    from ultralytics import YOLO

    return YOLO(path), (0 if torch.cuda.is_available() else "cpu")


@st.cache_resource(show_spinner=False, max_entries=24)
def detect_raw(model_key: str, img_key: str, conf: float, imgsz: int, _model, _device, _image: Image.Image):
    """Run the model ONCE on an image and keep every detection. The vehicle filter is applied afterwards, so
    changing the filter never re-runs the model. The args that start with _ are not part of the cache key."""
    t0 = time.perf_counter()
    result = _model.predict(_image, conf=conf, imgsz=imgsz, device=_device, verbose=False)[0]
    return result, (time.perf_counter() - t0) * 1000


def render(result, image: Image.Image, selected: list[str]):
    """Keep only the selected vehicle types (all if none selected) -> (annotated PIL image, detections DataFrame)."""
    cls = result.boxes.cls.tolist()
    idx = [i for i, c in enumerate(cls) if not selected or result.names[int(c)] in selected]
    annotated = Image.fromarray(result[idx].plot()[:, :, ::-1]) if idx else image  # plot() returns BGR -> RGB
    conf_, xyxy = result.boxes.conf.tolist(), result.boxes.xyxy.tolist()
    rows = [{"vehicle": result.names[int(cls[i])], "confidence": conf_[i],
             "x1": int(xyxy[i][0]), "y1": int(xyxy[i][1]), "x2": int(xyxy[i][2]), "y2": int(xyxy[i][3])} for i in idx]
    return annotated, pd.DataFrame(rows, columns=["vehicle", "confidence", "x1", "y1", "x2", "y2"])


def png_bytes(img: Image.Image) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ header
st.title(":material/directions_car: Vehicle detector")
st.caption("Finds vehicles in road photos, names each one and counts every type. Choose a model, then choose an image.")

# ------------------------------------------------------------------ model + sidebar
with st.sidebar:
    st.header(":material/tune: Settings")
    # ---- FUTURE USE (switched off for now) -------------------------------------------------------------
    # Upload box for your own weights. When you train a new model later (a new best.pt file), remove the
    # "# " at the start of the lines below. The new model then shows up as "Custom" in the model picker,
    # and you can try it in the demo without editing any other code.
    #
    # weights_up = st.file_uploader(
    #     "Use your own weights (.pt)", type=["pt"],
    #     help="OPTIONAL, for future use. Train a new model later, upload its best.pt here, and it appears as "
    #          "'Custom' in the model picker. Not needed for the normal demo.",
    # )
    # st.caption("Optional: for a model you train in the future.")
    weights_up = None       # delete this line when you switch the upload box on
    # -----------------------------------------------------------------------------------------------------

options: dict[str, Path] = {}
for label, info in MODEL_INFO.items():
    w = MODELS_DIR / info["run"] / "weights" / "best.pt"
    if w.exists():
        options[label] = w
if not options and FALLBACK_WEIGHTS.exists():
    options["Default model"] = FALLBACK_WEIGHTS
if weights_up is not None:
    custom = HERE / ".uploaded_weights.pt"
    custom.write_bytes(weights_up.getvalue())
    options["Custom"] = custom
if not options:
    st.error(
        "Train a model first (see the notebook), so that a best.pt file exists in the models folder.",
        title="No model file found",
    )
    st.stop()

# Step 1: choose the model
st.subheader("1. Choose the model")
labels = list(options)
picked = st.segmented_control("Model", labels, default=labels[0], key="model_choice", label_visibility="collapsed")
model_label = picked if picked in options else labels[0]
weights_path = options[model_label]
info = MODEL_INFO.get(model_label)

try:
    model, device = load_model(str(weights_path))
except Exception as exc:
    st.error(str(exc), title=f"Could not load {weights_path.name}")
    st.stop()

with st.container(border=True):
    if info:
        st.caption(info["blurb"])
        with st.container(horizontal=True):
            st.metric("Accuracy (mAP@0.5)", f"{info['test']['mAP@0.5']:.1%}", border=True,
                      help="Main score, measured on 564 test images the model never saw.")
            st.metric("Speed", f"{info['ms']:.1f} ms / image", border=True)
            st.metric("Model size", f"{info['params']} parameters", border=True)
            st.metric("Running on", "GPU" if device == 0 else "CPU", border=True)
    else:
        st.caption(f"Loaded `{weights_path.name}`. No saved test scores for this model.")
        st.metric("Running on", "GPU" if device == 0 else "CPU", border=True)

names = dict(model.names)
with st.sidebar:
    conf = st.slider("Confidence", 0.05, 0.95, 0.25, 0.05,
                     help="Higher = fewer boxes but surer. Lower = finds more, with more false alarms.")
    imgsz = st.select_slider("Image size", options=[320, 480, 640, 800, 960], value=640,
                             help="The model was trained at 640.")
    filter_slot = st.container()     # filled after detection, with only the vehicle types found in the image
    st.divider()
    st.caption(f"Model: **{model_label}** (`{weights_path.name}`)")
    st.caption(f"Classes: **{len(names)}**")

tab_detect, tab_perf, tab_about = st.tabs([":material/image_search: Detect", ":material/insights: Model performance", ":material/info: How it works"])

# ------------------------------------------------------------------ detect tab
with tab_detect:
    st.subheader("2. Choose an image")
    source = st.segmented_control("Image source", ["Upload", "Sample", "Camera"], default="Upload", key="source",
                                  label_visibility="collapsed")
    inputs: list[tuple[str, Image.Image]] = []

    if source == "Upload":
        files = st.file_uploader("Drop road photos here", type=IMAGE_TYPES, accept_multiple_files=True)
        for f in files or []:
            try:
                inputs.append((f.name, Image.open(f).convert("RGB")))
            except Exception:
                st.error(f"`{f.name}` is not a readable image.")
    elif source == "Sample":
        sample_files = sorted(p for p in SAMPLES.glob("*") if p.suffix.lower().lstrip(".") in IMAGE_TYPES) if SAMPLES.exists() else []
        if sample_files:
            pick = st.pills("Choose sample images", [p.name for p in sample_files], selection_mode="multi",
                            default=[sample_files[0].name])
            inputs = [(n, Image.open(SAMPLES / n).convert("RGB")) for n in pick or []]
        else:
            st.info("Add some images to the `samples/` folder to try them here.")
    else:
        shot = st.camera_input("Take a photo", label_visibility="collapsed")
        if shot is not None:
            inputs.append(("camera.png", Image.open(shot).convert("RGB")))

    if not inputs:
        with filter_slot:
            st.caption(":material/filter_alt: Vehicle filter: pick an image first. The list then shows only the types found in it.")
        st.info("Pick an image to start: upload photos, choose a sample or use the camera.", icon=":material/arrow_upward:")
    else:
        # 1) run the model on every image (cached, so moving a widget does not repeat the work)
        model_key = f"{weights_path}:{weights_path.stat().st_mtime}"
        raws = []
        with st.spinner(f"Detecting with {model_label}..."):
            for name, image in inputs:
                img_key = f"{name}:{hashlib.md5(image.tobytes()).hexdigest()}"
                result, ms = detect_raw(model_key, img_key, conf, imgsz, model, device, image)
                raws.append((name, image, result, ms))

        # 2) build the filter from what was actually found
        found = sorted({r.names[int(c)] for _, _, r, _ in raws for c in r.boxes.cls.tolist()})
        if "type_filter" in st.session_state:       # drop choices that are not in the new image
            st.session_state["type_filter"] = [t for t in st.session_state["type_filter"] if t in found]
        with filter_slot:
            if found:
                selected = st.multiselect("Show only these vehicles", found, key="type_filter",
                                          placeholder=f"All {len(found)} types found",
                                          help="Only the vehicle types found in this image are listed. Leave empty to show all.")
            else:
                selected = []
                st.caption(":material/filter_alt: Vehicle filter: no vehicles found, so there is nothing to filter.")

        # 3) show the results
        totals = pd.Series(dtype=float)
        for name, image, result, ms in raws:
            annotated, det = render(result, image, selected)
            with st.container(border=True):
                st.subheader(name)
                if selected:
                    st.caption(f"Showing only: {', '.join(selected)}")

                with st.container(horizontal=True):
                    st.metric("Vehicles found", len(det), border=True)
                    st.metric("Vehicle types", det["vehicle"].nunique(), border=True)
                    st.metric("Average confidence", f"{det['confidence'].mean():.0%}" if len(det) else "-", border=True)
                    st.metric("Time", f"{ms:.0f} ms", border=True)

                left, right = st.columns([3, 2], gap="medium")
                with left:
                    zoom = st.segmented_control("Zoom", ["Fit", "100%", "200%", "300%"], default="Fit", key=f"zoom_{name}",
                                                help="Zoom in to read small boxes. The picture scrolls inside the frame. "
                                                     "You can also hover over it and click the full-screen icon.") or "Fit"
                    t_res, t_orig = st.tabs(["Detected", "Original"])
                    scale = None if zoom == "Fit" else int(zoom[:-1]) / 100
                    for tab, pic, what in ((t_res, annotated, "with detected vehicles outlined"), (t_orig, image, "original")):
                        with tab:
                            if scale is None:
                                st.image(pic, width="stretch", alt=f"{name} {what}")
                            else:
                                with st.container(height=520):      # scrolls both ways when the picture is bigger than the frame
                                    st.image(pic, width=int(pic.width * scale), alt=f"{name} {what}, zoomed {zoom}")
                    st.download_button("Download result image", png_bytes(annotated), file_name=f"detected_{Path(name).stem}.png",
                                       mime="image/png", icon=":material/download:", key=f"png_{name}")
                with right:
                    if det.empty:
                        st.warning("None of the selected types are in this image." if selected
                                   else "No vehicles found. Try lowering the confidence in the sidebar.")
                    else:
                        counts = det["vehicle"].value_counts()
                        totals = totals.add(counts, fill_value=0)
                        st.markdown("**Count per vehicle type**")
                        st.bar_chart(counts, horizontal=True, height=min(60 + 34 * len(counts), 360), alt="Vehicles per type")
                        with st.expander("All detections"):
                            st.dataframe(
                                det[["vehicle", "confidence"]], hide_index=True, alt="Detections table",
                                column_config={"confidence": st.column_config.ProgressColumn("confidence", min_value=0, max_value=1, format="percent")},
                            )
                            st.download_button("Download detections (CSV)", det.to_csv(index=False).encode(), file_name=f"detections_{Path(name).stem}.csv",
                                               mime="text/csv", icon=":material/table:", key=f"csv_{name}")

        if len(inputs) > 1 and not totals.empty:
            st.subheader("Total across all images")
            st.bar_chart(totals.astype(int), alt="Total vehicles per type across all images")

# ------------------------------------------------------------------ performance tab
with tab_perf:
    known = {k: v for k, v in MODEL_INFO.items() if k in options}
    if len(known) > 1:
        st.markdown("**All models, measured on the same 564 test images**")
        cmp_df = pd.DataFrame(
            [{"model": k, **v["test"], "ms / image": v["ms"], "parameters": v["params"]} for k, v in known.items()]
        )
        st.dataframe(cmp_df, hide_index=True, alt="Comparison of all models on the test set",
                     column_config={c: st.column_config.NumberColumn(c, format="%.3f") for c in ["mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall"]})
        st.divider()

    if not info:
        st.info("This model has no saved test scores. Pick YOLO11s or YOLO11n to see them.")
    else:
        st.markdown(f"**{model_label}: scores on the test set**")
        t = info["test"]
        with st.container(horizontal=True):
            st.metric("mAP@0.5", f"{t['mAP@0.5']:.0%}", help="Main detection score: boxes that overlap the truth by 50%+ and have the right class.", border=True)
            st.metric("mAP@0.5:0.95", f"{t['mAP@0.5:0.95']:.0%}", help="Stricter score: also rewards very tight boxes.", border=True)
            st.metric("Precision", f"{t['Precision']:.0%}", help="Of the vehicles the model reports, how many are real.", border=True)
            st.metric("Recall", f"{t['Recall']:.0%}", help="Of the real vehicles, how many the model finds.", border=True)

        ap = pd.Series(info["ap"]).sort_values(ascending=False)
        c1, c2 = st.columns([3, 2], gap="medium")
        with c1:
            st.markdown("**Accuracy per vehicle type (AP@0.5)**")
            st.bar_chart(ap, horizontal=True, height=420, alt="Average precision per vehicle class")
        with c2:
            st.markdown("**Details**")
            st.dataframe(ap.rename("AP50").rename_axis("class").reset_index(), hide_index=True, height=420, alt="Per class results",
                         column_config={"AP50": st.column_config.ProgressColumn("AP@0.5", min_value=0, max_value=1, format="percent")})
        weak = ap[ap < 0.5].index.tolist()
        if weak:
            st.warning(f"Weakest: {', '.join(weak)}. These types have few training examples or look like other classes.",
                       title="Where the model struggles")

        run_dir = MODELS_DIR / info["run"]
        imgs = [(run_dir / "results.png", "Training curves"), (run_dir / "confusion_matrix_normalized.png", "Confusion matrix")]
        imgs = [(p, c) for p, c in imgs if p.exists()]
        if imgs:
            cols = st.columns(len(imgs), gap="medium")
            for col, (p, cap) in zip(cols, imgs):
                with col:
                    st.image(str(p), caption=cap, width="stretch", alt=cap)

# ------------------------------------------------------------------ about tab
with tab_about:
    st.markdown(
        """
**What it does.** A YOLO11 network (the `n` nano or `s` small size, your choice above) looks at the whole photo once and returns a box, a vehicle type and a confidence for every vehicle it sees.

**The 11 types it knows:** articulated truck, bicycle, bus, car, motorcycle, motorized vehicle, non-motorized vehicle,
pedestrian, pickup truck, single-unit truck, work van.

**How to get better results**
- Use clear, well-lit photos where vehicles are not tiny.
- Lower the confidence slider if vehicles are missed; raise it if you see false boxes.
- Cars, buses and trucks are the most reliable. Rare types such as bicycles and non-motorized vehicles have far fewer training examples.

**Which model?** YOLO11s is more accurate, YOLO11n is faster and smaller. Both run in real time.

**Limits.** Trained on 4,500 images, so unusual angles, night scenes and heavy occlusion can fail.
        """
    )
    st.caption("Train again from `notebooks/part1_vehicle_detection.ipynb`.")
