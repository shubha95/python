# Autonomous Driving Capstone: Project Report

This report explains both parts of the project: what was done, which tools were used, what was found, and what the limits are. It is written for a learner who needs to understand the work and explain it to an examiner.

| Part | Question | Notebook |
|---|---|---|
| **Part 1** | Can a CNN find every vehicle in a road photo, draw a box and name its type? | `notebooks/part1_vehicle_detection.ipynb` |
| **Part 2** | How is Tesla Autopilot used, and what do the fatal-crash records say about road safety? | `notebooks/part2_tesla_eda.ipynb` |
| **Demo** | A web app that runs the Part 1 models on any photo | `app.py` |

---

# Part 1: Vehicle detection with YOLO11

## 1.1 The task
**Object detection** means finding every object in an image, drawing a bounding box around it, and naming its class. It is different from classification, which gives one label for the whole image.

The system must name **11 vehicle types**: articulated_truck, bicycle, bus, car, motorcycle, motorized_vehicle, non-motorized_vehicle, pedestrian, pickup_truck, single_unit_truck, work_van.

## 1.2 Tools used
| Tool | Used for |
|---|---|
| Python, Jupyter | The code, run cell by cell |
| PyTorch (CUDA) | The deep-learning engine, running on the GPU |
| Ultralytics YOLO11 | The detection model, plus its training, testing and prediction code |
| pandas, numpy | Tables and numbers |
| matplotlib, Pillow | Charts, and drawing boxes on images |
| Streamlit | The demo web app |
| Hardware | Laptop with an NVIDIA RTX 2050, 4 GB video memory |

## 1.3 The data
- **5,626 images** with **17,967 boxes** (about 3.2 boxes per image). No corrupt images.
- Two image sizes: 720 x 480 (4,462 images) and 342 x 228 (1,164 images).
- Labels came as a CSV with one row per box: `image_id, class, xmin, ymin, xmax, ymax` (pixels).
- Boxes were converted to YOLO format: `class x_center y_center width height`, each as a fraction (0 to 1) of the image size.

**Split by image (80 / 10 / 10):**
| Set | Images | Purpose |
|---|---|---|
| Train | 4,500 | The model learns from these |
| Validation | 562 | Checked each epoch to pick the best checkpoint and stop early |
| Test | 564 | Kept hidden until the end, for an honest score |

Splitting by image (not by box) avoids **data leakage**, where boxes from one photo would appear in both training and test.

**Boxes per class (the main problem in this data):**
| Class | Boxes |
|---|---|
| car | 12,076 |
| pickup_truck | 2,136 |
| motorized_vehicle | 1,295 |
| bus | 561 |
| work_van | 462 |
| articulated_truck | 461 |
| pedestrian | 340 |
| single_unit_truck | 303 |
| bicycle | 130 |
| non-motorized_vehicle | 108 |
| motorcycle | 95 |

The data is heavily **imbalanced**: cars make up about 67% of all boxes. The model sees far fewer examples of rare classes, so it learns them less well.

## 1.4 Method
**Model choice.** YOLO ("You Only Look Once") is a one-stage detector: it predicts all boxes in one pass, which makes it fast enough for real time. Faster R-CNN is more careful but slower, and SSD is older. Two YOLO11 sizes were compared:

| | YOLO11n (nano) | YOLO11s (small) |
|---|---|---|
| Parameters | 2.6 million | 9.5 million |
| Measured in notebook cell 29 | 16.7 ms / image | 21.1 ms / image |
| Measured in test run (model only) | 5.5 ms | 12.8 ms |
| File size | 5.5 MB | 19.2 MB |

**Transfer learning.** Both models start from weights pretrained on COCO (about 118,000 images with cars, buses and trucks). They already know edges and wheels, so they only had to learn our 11 types.

**Training settings.** Settings the person chooses (not learned) are *hyperparameters*:
- `imgsz=640`: every image resized to 640 px.
- `batch`: images per step (8 for the nano model, 4 for the small one, to fit 4 GB).
- `epochs`: full passes over the training set.
- `lr0=0.01` with SGD: the learning rate (size of each weight update). `cos_lr` shrinks it smoothly over training.
- `patience`: early stopping if validation does not improve.
- **Augmentation** (applied to training images only): left-right flip, scale +/-50%, brightness and colour changes, and mosaic (4 images stitched into one). This reduces overfitting.
- **Loss** has three parts that should all fall: `box_loss` (box position), `cls_loss` (vehicle type) and `dfl_loss` (edge precision).

## 1.5 How accuracy is measured
- **IoU**: overlap area divided by combined area of the predicted and true box. A prediction is correct if IoU is at least 0.5 and the class matches.
- **Precision**: of the boxes drawn, how many are right.
- **Recall**: of the real vehicles, how many were found.
- **AP**: area under the precision-recall curve for one class. **mAP** is the mean over all 11 classes.
  - **mAP@0.5** (main score) uses IoU 0.5.
  - **mAP@0.5:0.95** is stricter and rewards tight boxes.
- **Target** agreed before training: mAP@0.5 of at least 0.50.

## 1.6 Experiments and results
Four models were trained and all were scored on the **same 564 test images**.

| Model | What it is | Epochs | Training time |
|---|---|---|---|
| **A** `vehicles_yolo11n` | YOLO11n from COCO weights | 50 | 64 min |
| **B** `vehicles_yolo11n_v2` | A's weights trained further (100 planned) | **31** (stopped early) | 42 min |
| **C** `vehicles_yolo11n_v2-2` | A's weights trained further | 40 | 54 min |
| **D** `vehicles_yolo11s` | YOLO11s from COCO weights | 50 | 130 min |

**Test-set scores:**
| Score | A | B | C | **D (YOLO11s)** |
|---|---|---|---|---|
| mAP@0.5 | 0.650 | 0.612 | 0.642 | **0.676** |
| mAP@0.5:0.95 | 0.488 | 0.460 | 0.483 | **0.512** |
| Precision | 0.629 | 0.586 | 0.617 | **0.662** |
| Recall | 0.626 | 0.600 | 0.647 | **0.670** |

All four beat the 0.50 target.

**Accuracy per class (AP@0.5):**
| Class | A | B | C | D |
|---|---|---|---|---|
| bus | 0.938 | 0.935 | 0.953 | 0.955 |
| car | 0.914 | 0.909 | 0.917 | 0.926 |
| articulated_truck | 0.891 | 0.871 | 0.917 | 0.912 |
| pickup_truck | 0.858 | 0.843 | 0.852 | 0.885 |
| motorcycle | 0.868 | 0.786 | 0.878 | 0.867 |
| bicycle | 0.668 | 0.609 | 0.644 | 0.592 |
| work_van | 0.608 | 0.581 | 0.607 | 0.603 |
| pedestrian | 0.486 | 0.410 | 0.467 | 0.554 |
| motorized_vehicle | 0.443 | 0.389 | 0.457 | 0.463 |
| single_unit_truck | 0.431 | 0.361 | 0.329 | 0.574 |
| non-motorized_vehicle | 0.049 | 0.037 | 0.038 | 0.109 |

### What the results mean
1. **YOLO11s is the best model.** It is higher on all four main scores and better in 8 of 11 classes. The biggest gains are single_unit_truck (+0.14) and pedestrian (+0.07). It is about 2.3 times slower per image, but still runs at roughly 78 images per second.
2. **Training the nano model longer did not help.** C ended slightly below A (0.642 vs 0.650). B was worse because it stopped at epoch 31 of a 100-epoch plan, so the cosine learning-rate schedule never reached its low-rate end. Changing the model or the data helps more than extra epochs on the same data.
3. **Rare classes stay weak.** non-motorized_vehicle (108 boxes) scores 0.04 to 0.11 for every model. No model size fixes a lack of examples.
4. **Validation scores run higher than test scores** (YOLO11s: 0.700 on validation, 0.676 on test), which is why the final choice was made on the test set.
5. **Caution:** the test set has only 564 images, so the gap between A and D (0.026) is modest. It is supported by D winning on every main score and on most classes.

### Error analysis (model A, confidence 0.25)
| True vehicles | Predicted | Correct | Missed | False alarms |
|---|---|---|---|---|
| 1,734 | 1,845 | 1,460 | 274 | 385 |

The model missed 274 of 1,734 real vehicles (about 16%) and drew 385 boxes that matched nothing. On six sample test images, recall per image was lowest (0.33 and 0.60) on the two images chosen for having the smallest vehicles, 1.00 on the two random images, and 0.78 and 0.96 on the two most crowded images. So small vehicles are the clearest weak spot; the worst-error pictures (`outputs/part1/5_4_worst_errors.png`) show the details.

## 1.7 The demo app (`app.py`)
A Streamlit web app with a dark theme:
1. **Choose the model** (YOLO11s or YOLO11n). A card shows its test accuracy, speed, size and whether it runs on GPU or CPU.
2. **Choose an image**: upload, built-in sample, or camera.
3. Results show the boxes, counts per vehicle type, confidence, a download button, and a **zoom** control (Fit, 100%, 200%, 300%) for reading small boxes.
4. A **vehicle filter** that lists only the types found in the chosen image.
5. A **Model performance** tab with scores, per-class accuracy, and training curves for the chosen model.

The upload box for custom weights is switched off in the code and can be enabled later (see the comment in `app.py`).

Run it: `cd capstun/autonomous_driving`, then `streamlit run app.py`.

## 1.8 Limits and next steps
- Weak classes need **more labelled examples**, or similar classes could be merged.
- Possible next steps: a larger image size (`imgsz=800`), a larger model trained on a bigger GPU (for example Google Colab), and cleaning labels in the worst error images.
- The data is only 4,500 training images, so night scenes, odd angles and heavy occlusion can fail.

---

# Part 2: Tesla fatal-crash data analysis (EDA)

## 2.1 The task
**Exploratory data analysis (EDA)** means loading a dataset, cleaning it, and answering questions with counts and charts. Data file: `data/raw/Tesla - Deaths.csv`, a record of fatal crashes involving Tesla vehicles.

Brief tasks covered:
| Task | What was done |
|---|---|
| 1a | Load, inspect and clean the data |
| 1b | Drop columns that are not needed |
| 2a | Events by date, year, weekday, state and country |
| 2b | Deaths per accident, drivers, occupants, cyclists and pedestrians, other vehicles |
| 2c | Events by Tesla model |
| 2d | Verified Autopilot deaths |

Tools: Python, pandas (tables), matplotlib (charts). Charts are saved in `outputs/part2/`.

## 2.2 The data
- File: **307 rows x 24 columns**. One row is meant to be one accident.
- Main columns: year, date, country, state, deaths, Tesla driver, Tesla occupant, other vehicle, cyclists/pedestrians, model, Autopilot claimed, verified Tesla Autopilot deaths, and a verified + NHTSA SGO column.
- In the count columns, `-` means zero, so pandas read them as text.
- Many columns are mostly empty (Deceased 1 to 4, note). These hold names of victims, so they were dropped.

## 2.3 Cleaning
Steps in the notebook:
1. Rename the columns to short names (matched by keywords, since the original names have spaces and symbols).
2. Check data types, missing values and duplicates (0 duplicates).
3. Turn `-` and blanks into 0 and convert count columns to numbers.
4. Convert dates, and fill the year from the date.
5. Tidy text columns (country, state, model).
6. Drop text and name columns (`description`, `source`, `note`, `deceased_1..4`, `case`) and empty extra columns.

## 2.4 Important data-quality finding
**The last 13 rows of the CSV are not accidents.** They have no case number and no date. They are total or note rows, for example one with 353 deaths and 117 Tesla drivers, one with 92 deaths, and one note saying "AutoPilot released Oct 14, 2015". The notebook's cleaning step removes only rows that are completely empty or have no year and zero deaths, so the five of these rows that contain numbers stay in the data and are counted as accidents.

Another small problem: one row has the year **202** (the date shows it is **2020-09-17**), and the country **Holland** is listed separately from **Netherlands**.

**Effect on the numbers the notebook currently shows:**
| Number | As shown in the saved notebook | Corrected (294 real events) |
|---|---|---|
| Events | 299 | **294** |
| Total deaths | 3,075 | **353** |
| Average deaths per event | 10.28 | **1.20** |
| Largest "accident" | 2,013 deaths | **4 deaths** |
| Events with Tesla driver death | 122 (2,371 drivers) | **117 (117 drivers)** |
| Events with occupant death | 48 (16.1%) | **43 (14.6%)** |
| Events with cyclist/pedestrian death | 49 | **44** |
| Events with other-vehicle deaths | 115 | **110** |
| Verified Autopilot deaths | 2,153 | **19** |
| Years covered | 202 to 2022 | **2013 to 2022** |

The corrected totals agree with the dataset's own total row (353 deaths, 117 drivers), which supports the corrected numbers. **The figures in section 2.5 are the corrected ones.** The fix in the notebook is to keep only rows that have a case number (or a date). The saved charts for deaths per accident, deaths by victim type, occupant share, cyclist/pedestrian per year and verified Autopilot deaths were drawn from the uncorrected data, so they should be regenerated after the fix.

## 2.5 Findings (corrected, 294 events, 2013 to 2022)

### Events over time (task 2a)
| Year | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 |
|---|---|---|---|---|---|---|---|---|---|---|
| Events | 2 | 4 | 5 | 15 | 11 | 18 | 46 | 40 | 58 | 95 |

- Events rise sharply, with **95 in 2022**, the most of any year. Tesla sold many more cars each year, so more events does not by itself mean the cars became less safe. More reporting may also play a part.
- The busiest month was **May 2022** (14 events). The most events on one day was 3 (2022-06-20, 2022-05-28 and 2019-11-20).

**By day of the week:** Saturday 53, Sunday 49, Friday 45, Monday 43, Wednesday 41, Tuesday 35, Thursday 28. Weekends are the highest, which fits more leisure driving.

**By country (top 10):** USA 215, China 16, Germany 11, Canada 10, Netherlands 9 (including 3 filed as "Holland"), UK 5, Norway 4, Switzerland 3, Taiwan 3, Australia 2. There are 22 countries in total.

**By US state:** California 91, Florida 32, Georgia 9, Arizona 8, Pennsylvania 7, New York 6, Ohio 6, Utah 5. Events appeared in 33 states. California and Florida together account for more than half of US events.

![Events by day of the week](outputs/part2/events_by_weekday.png)
![Top US states](outputs/part2/events_by_state.png)
![Events per month](outputs/part2/events_per_month.png)

### Deaths in each accident (task 2b)
| Deaths in the accident | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Events | 247 | 38 | 6 | 3 |

Total **353 deaths**, average **1.20 per event**. About 84% of accidents killed exactly one person.

| Question | Result |
|---|---|
| Tesla driver died | 117 events (**39.8%**), 117 drivers |
| One or more Tesla occupants (passengers) died | 43 events (**14.6%**), 48 people |
| Cyclist or pedestrian died | 44 events (**15.0%**), 46 people. By year: 2013 1, 2015 1, 2016 3, 2017 2, 2018 1, 2019 6, 2020 6, 2021 8, 2022 16 |
| Tesla driver/occupant **and** cyclist/pedestrian died in the same event | **1** event |
| Deaths in another vehicle | 110 events (**37.4%**), 130 people |

By type of victim: Tesla drivers 117, Tesla occupants 48, people in other vehicles 130, cyclists and pedestrians 46 (341 in total; the remaining 12 of the 353 deaths are not split by type in the file).

Note: the dataset's `TSLA+cycl / peds` column has a value above zero in 181 rows. It appears to be a combined count (a Tesla person or a cyclist/pedestrian), so it is not the same as the "and" count above. This reading is an inference from the numbers, not from documentation.

### Tesla models (task 2c)
| Model | Events | Deaths | Average deaths per event |
|---|---|---|---|
| Not recorded | 181 | 219 | 1.21 |
| S | 45 | 53 | 1.18 |
| 3 | 39 | 47 | 1.21 |
| X | 17 | 19 | 1.12 |
| Y | 10 | 13 | 1.30 |
| "1" and "2" (unclear labels) | 1 each | 1 each | 1.00 |

- **62% of events have no model recorded**, so any conclusion about models is weak.
- Among known models, **S has the most events** (45), then 3 (39). This reflects how many of each model were sold and for how long, since the file does not give the number of cars on the road. It does not show which model is less safe.

### Verified Autopilot deaths (task 2d)
| Measure | Value |
|---|---|
| Events with a verified Autopilot death | 16 of 294 (**5.4%**) |
| **Verified Autopilot deaths** | **19** (5.4% of 353 deaths) |
| Events where Autopilot use was claimed | 35 (38 deaths) |
| Verified plus deaths reported to NHTSA (SGO) | 27 |

Claimed against verified:
| | Verified | Not verified |
|---|---|---|
| **Autopilot claimed** | 14 | 21 |
| **Not claimed** | 2 | 257 |

- Only **14 of 35 claims (40%)** were verified. Most claims could not be confirmed.
- Verified deaths by year: 2016 2, 2018 2, 2019 6, 2020 1, 2021 1, 2022 7 (none before 2016; Autopilot was released in October 2015 according to the file's own note).
- By country: USA 16, China 1, Japan 1, Norway 1. By model: Model 3 has 7, S 5, X 1, Y 1, and 5 have no model recorded.

## 2.6 Limits of this analysis
- This is **not** a safety comparison. The data contains only fatal crashes, so it cannot give a death rate per mile or per car, and cannot say whether Autopilot is safer or riskier than human driving. For that you would need the number of cars, miles driven, and crashes without deaths.
- The data looks like a compiled list of reported crashes, so some may be missing, and later years may be better recorded.
- Most events have no model, and the claimed/verified columns depend on what investigators confirmed.

---

# What each part teaches
| Skill | Part 1 | Part 2 |
|---|---|---|
| Problem type | Computer vision (object detection) | Data analysis (EDA) |
| Key data issue | Imbalanced classes | Total rows mixed in with real records |
| Measure of success | mAP, precision, recall | Counts, shares, trends |
| Main lesson | A bigger model beat more training on the same data | Always check totals and outliers before trusting a number |

# Files
| Path | Content |
|---|---|
| `notebooks/part1_vehicle_detection.ipynb` | Part 1 notebook |
| `notebooks/part2_tesla_eda.ipynb` | Part 2 notebook |
| `models/vehicles_yolo11s/`, `models/vehicles_yolo11n/` | The two main trained models and their training curves |
| `models/final_vehicle_detector.pt` | The model file saved by notebook cell 73 (currently YOLO11s) |
| `outputs/part1/` | Part 1 charts, tables and `part1_summary.json` |
| `outputs/part2/` | Part 2 charts |
| `app.py` | The demo app |
| `README.md` | How to run everything on another machine |
