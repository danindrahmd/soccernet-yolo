# YOLO player detection on SoccerNet Tracking

How well do the five latest YOLO versions in the Ultralytics library (YOLOv9, YOLOv10, YOLO11, YOLO12, YOLO26) detect football players on the pitch? Each model is used **COCO-pretrained, without fine-tuning on football data**, keeping only its `person` class. It is evaluated on the [SoccerNet](https://www.soccer-net.org/data) **Tracking 2023 test split**.

**Answer:** YOLO26-s is the best all-round choice. It has the highest recall, F1 and AP50-95 at both image sizes, and at 640 px it is one of the three fastest models. At full resolution, though, all five versions are within 0.7 AP50 of each other. They differ mostly on small, distant players and at the lower resolution.

## Data

- **Dataset:** SoccerNet Tracking 2023, test split (`test.zip`, 8.7 GB, from Hugging Face `SoccerNet/SN-Tracking-2023`; SHA-256 `46b24873…6716`).
- **Content:** 49 broadcast clips from professional matches, each 30 s long at 25 fps, 1920×1080 (36,750 frames). Every frame has a bounding box and a track ID for each player, goalkeeper, referee, the ball and a few "other" people.
- **Sample used:** 1 frame per second (every 25th frame) gives **1,470 frames with 21,268 labelled people**. The ball is excluded. Consecutive frames are near-duplicates, so using all of them would add little information.
- **Not used:**
  - The train split, because nothing is trained.
  - The challenge split, because its labels are hidden.
  - Ball Action Spotting, because it has event timestamps and no player boxes.

## Method

1. **Models:** YOLOv9-s, YOLOv10-s, YOLO11-s, YOLO12-s and YOLO26-s (Ultralytics 8.4.225). Using the same "s" size keeps the comparison fair. Other YOLO variants released outside Ultralytics (for example YOLOv13) are not included, so that every model runs through the same pipeline.
2. **Inference:** each model runs at image sizes **1280 px** (close to native resolution) and **640 px** (the YOLO default), with the `person` class only.
3. **Matching:** a detection is correct if its IoU (intersection-over-union: overlap area ÷ area covered by both boxes) with an unmatched labelled box is **≥ 0.5**. Detections are matched greedily from highest to lowest confidence.
4. **Metrics:**
   - **AP50, AP75, AP50-95:** COCO-style, 101-point interpolation.
   - At confidence ≥ 0.25: **precision, recall, F1** and false positives per frame.
   - **Precision excluding unlabelled people:** false positives that overlap no labelled person (IoU < 0.1) are ignored, because they are mostly real people the dataset doesn't label.
   - **Recall by role and by box height.**
5. **Speed:**
   - Median time of `model.predict()` per frame (pre-processing + inference + post-processing), batch size 1, with images preloaded so disk reads are excluded.
   - 200 frames per round, 3 rounds, model order alternated between rounds.
   - Hardware: AMD Radeon RX 7600, PyTorch 2.10 with ROCm 7.14 (nightly build).

## Quantitative results

Full tables: [`results/tables.md`](results/tables.md). Raw output: [`results/results.json`](results/results.json). Values are in %, except parameters, false positives per frame and ms.

### Image size 1280

| Model | Params (M) | AP50 | AP75 | AP50-95 | Precision | Precision excl. unlabelled | Recall | F1 | FP / frame | ms / frame |
|---|---|---|---|---|---|---|---|---|---|---|
| YOLOv9-s | 7.32 | 86.5 | 51.7 | 50.2 | 85.0 | 93.5 | 88.4 | 86.7 | 2.25 | 28.4 |
| YOLOv10-s | 8.13 | 87.0 | 51.6 | 50.2 | 84.8 | 92.8 | 89.0 | 86.9 | 2.30 | 25.1 |
| YOLO11-s | 9.46 | 86.8 | 51.8 | 50.3 | 83.3 | 93.0 | 89.4 | 86.3 | 2.59 | 28.5 |
| YOLO12-s | 9.29 | **87.2** | **52.8** | 50.8 | 83.7 | **93.8** | 89.7 | 86.6 | 2.53 | 35.8 |
| YOLO26-s | 10.01 | **87.2** | **52.8** | **50.9** | **85.2** | 93.4 | **90.3** | **87.6** | 2.28 | 30.1 |

### Image size 640

| Model | AP50 | AP75 | AP50-95 | Precision | Precision excl. unlabelled | Recall | F1 | FP / frame | ms / frame |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv9-s | 83.2 | 41.0 | 43.7 | 90.1 | 93.1 | 82.6 | 86.2 | 1.31 | 18.9 |
| YOLOv10-s | 83.8 | 41.3 | 43.8 | 90.4 | 93.1 | 81.3 | 85.6 | 1.24 | 15.2 |
| YOLO11-s | 84.3 | 43.7 | 45.4 | 89.1 | 92.5 | 85.0 | 87.0 | 1.50 | **14.9** |
| YOLO12-s | **85.2** | 44.9 | 46.2 | **91.4** | **94.2** | 82.3 | 86.6 | **1.11** | 18.9 |
| YOLO26-s | 85.0 | **46.0** | **46.7** | 90.8 | 93.6 | **85.5** | **88.0** | 1.26 | 15.4 |

### Recall by role and by box height (1280 px)

| Model | Player | Goalkeeper | Referee | Other* | Under 50 px | 50–100 px | Over 100 px |
|---|---|---|---|---|---|---|---|
| YOLOv9-s | 88.9 | 86.2 | 83.9 | 92.3 | 38.2 | 84.3 | 92.3 |
| YOLOv10-s | 89.5 | 88.3 | 84.1 | 98.1 | 46.1 | 85.4 | 92.5 |
| YOLO11-s | 89.9 | 89.4 | 84.0 | 98.1 | 46.7 | 85.8 | 92.8 |
| YOLO12-s | 90.1 | 89.7 | 85.3 | 96.2 | 45.7 | 86.1 | 93.2 |
| YOLO26-s | **90.6** | **90.5** | **86.2** | **100.0** | **47.4** | **87.2** | **93.4** |

\* "Other" is only 52 boxes, from 2 clips. Box-height groups contain 304, 8,379 and 12,585 boxes.

![Accuracy at 1280](results/fig1_accuracy_1280.png)
![Recall by box height](results/fig2_recall_by_size.png)
![Accuracy vs speed](results/fig3_accuracy_vs_speed.png)

### Findings

1. **At full resolution the five versions are nearly tied:** AP50 is 86.5–87.2. Detecting a clearly visible person is already handled well by every recent COCO-trained YOLO.
2. **YOLO26-s is the best all-round model.** It has the highest recall, F1 and AP50-95 at both sizes, and at 640 px it runs at 15.4 ms, against 14.9 ms for the fastest model.
3. **YOLO12-s is as accurate as YOLO26-s but consistently the slowest:** 35.8 ms at 1280 px (+19% vs YOLO26-s) and 18.9 ms at 640 px (+23%). At 1280 px, the other four models (25–30 ms) are within run-to-run variation of each other.
4. **Dropping to 640 px hurts box fit more than detection.** It is about 1.5–2.0× faster.

   | Model | AP50 change | AP75 change | Recall change |
   |---|---|---|---|
   | YOLOv9-s | −3.3 | −10.7 | −5.8 |
   | YOLOv10-s | −3.2 | −10.3 | −7.7 |
   | YOLO11-s | −2.5 | −8.1 | −4.4 |
   | YOLO12-s | −2.0 | −7.9 | −7.4 |
   | YOLO26-s | −2.2 | −6.8 | −4.8 |

   Newer models lose less. Precision rises at 640 px because fewer far-away unlabelled people are detected.
5. **Small, distant players are the main weakness.** Only 38–47% of people under 50 px tall are found. This is the clearest generational gap: 38% for YOLOv9-s versus 46–47% for every newer version.
6. **Referees are found least often:** 84–86% recall, against 89–91% for players.
7. **Much of the measured "precision error" is unlabelled people.** At 1280 px, 57–66% of false positives overlap no labelled person. Ignoring those raises precision from 83–85% to about 93% for every model. The remaining errors are mostly duplicate or loosely fitted boxes in crowds.
8. **Box fit limits AP50-95.** AP50 is about 87 but AP50-95 only about 50. The detectors find the players, but their boxes don't follow SoccerNet's annotation style tightly.

## Qualitative analysis

Four kinds of hard frame were selected automatically from the same sample (`scripts/qualitative.py`). Each image shows **YOLOv9-s (left)** against **YOLO26-s (right)** at 1280 px. Green = correct detection, red = false positive, yellow = missed labelled person.

**Crowded goalmouth (occlusion):** SNMOT-122, frame 151, cropped.
![Crowded](results/qualitative/crowded.jpg)
When players overlap in a pile-up, both models merge or skip people. YOLOv9-s misses 3 of 20 and YOLO26-s misses 2. YOLO26-s also adds one box that falls between two overlapping players. Separating occluded players is where all models struggle most within a single frame.

**Unlabelled people off the pitch:** SNMOT-140, frame 426.
![Unlabelled](results/qualitative/unlabelled.jpg)
Both models find all 5 labelled players. The 13–14 "false positives" are real people: stewards in high-visibility vests, substitutes warming up, staff on the touchline and a ball boy. The dataset only labels people on the pitch, so these count as errors. This is why precision is understated (finding 7).

**Distant players during a camera pan:** SNMOT-132, frame 426, cropped.
![Distant](results/qualitative/distant.jpg)
The red boxes sit on the distant players, but the yellow labels are shifted sideways, so only 5 of 20 count as found. Matching this image against the labels of the **next** frame finds 17 of 19. This is a label-timing issue, not a model failure (see below).

**Motion blur:** SNMOT-199, frame 676.
![Missed](results/qualitative/missed.jpg)
During a fast pan the image is blurred. YOLOv9-s detects almost none of the distant players (2 of 22 correct). YOLO26-s still produces boxes on most of them (4 correct, plus 17 more boxes beside the labels), but the boxes land beside the labels, not on them. A one-frame label offset doesn't explain this frame. Under blur, YOLO26-s keeps detecting where YOLOv9-s gives up, but its localisation is poor.

### Label timing in SoccerNet

In **24 of the 49 test clips**, YOLO26-s detections match the labels of frame *f+1* better than those of frame *f*. In the other 25 clips, frame *f* matches best. No clip matches *f−1* or ±2 best. This suggests the labels lag the video by one frame in about half the clips, which is most visible during camera pans (`scripts/check_offset_per_clip.py`, [`results/label_offset_per_clip.json`](results/label_offset_per_clip.json)). Using the shifted labels would raise overall recall from 90.6% to 91.8%. All results above use the official labels as given. The effect is the same for every model, so it does not change the ranking, but it slightly understates absolute recall.

## Conclusion

For detecting football players without fine-tuning, use **YOLO26-s**. It is the most accurate at both resolutions and among the fastest at 640 px. Run at 1280 px when distant players matter, or at 640 px for about 2× speed at a cost of 2–3 AP50. The remaining weaknesses are small or occluded players and box fit. Fine-tuning on the SoccerNet Tracking train split is the natural next step to address both.

## Limitations

- **No fine-tuning.** Only the "s" model size was tested. COCO already contains a `person` class, so this measures transfer from COCO to broadcast football, not zero-shot detection of a new class.
- **Labels cover only people on the pitch,** so detections of stewards, staff and spectators count as false positives. The adjusted precision column estimates this effect.
- **About half the clips show a one-frame label offset.** Official labels are used as given.
- **Correlated frames:** frames 1 s apart in the same clip are correlated, so the effective sample is smaller than 1,470. There is a single accuracy run and no confidence intervals, so treat differences under about 0.5 points as ties.
- **Speed was measured on one consumer AMD GPU** with a nightly ROCm build. Other hardware or TensorRT/ONNX export may rank models differently.

## Reproduce

```
python -m venv .venv
# NVIDIA: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# AMD RX 7000 (Windows, ROCm): pip install torch torchvision --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/
.venv\Scripts\pip install ultralytics SoccerNet pandas matplotlib opencv-python

# data (either)
.venv\Scripts\python scripts\download.py data <SoccerNet NDA password>
curl -L -C - -o test.zip https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/test.zip
.venv\Scripts\python scripts\check_zip.py test.zip      # verify every file's CRC after a resumed download

.venv\Scripts\python scripts\evaluate.py <path>\tracking\test results            # accuracy, ~15 min on GPU
.venv\Scripts\python scripts\benchmark_speed.py <path>\tracking\test results     # controlled latency
.venv\Scripts\python scripts\make_report.py results                             # tables + charts
.venv\Scripts\python scripts\qualitative.py <path>\tracking\test results\qualitative
.venv\Scripts\python scripts\check_offset_per_clip.py <path>\tracking\test results\label_offset_per_clip.json
```

| Script | Purpose |
|---|---|
| `evaluate.py` | Runs the 5 models at 2 sizes and computes all accuracy metrics |
| `benchmark_speed.py` | Controlled latency benchmark |
| `make_report.py` | Builds `tables.md` and the charts |
| `qualitative.py` | Picks hard frames and draws the side-by-side comparisons |
| `check_offset_per_clip.py`, `check_alignment.py` | Label-timing analysis |
| `audit.py` | Role audit and false-positive breakdown |
| `download.py`, `check_zip.py` | Data download and integrity check |

The dataset isn't included here. Download it from SoccerNet under their terms.
