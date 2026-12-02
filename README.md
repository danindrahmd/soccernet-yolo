# YOLO player detection on SoccerNet Tracking

Zero-shot comparison of the 5 latest YOLO versions (YOLOv9, YOLOv10, YOLO11, YOLO12, YOLO26, all "s" size, COCO-pretrained `person` class) for detecting football players on the pitch, evaluated on the [SoccerNet](https://www.soccer-net.org/data) **Tracking** test split (49 clips, 1080p).

## Method
- Sample every 25th frame (1 frame per second) of each clip.
- Ground truth: players, goalkeepers, referees (ball excluded).
- Metrics: AP50, AP75, AP50-95, precision / recall / F1 at conf 0.25, false positives per frame, recall by role and by box height, latency per frame (AMD Radeon RX 7600, ROCm).
- Each model runs at image size 1280 and 640.

## Reproduce
```
python -m venv .venv
# NVIDIA: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# AMD RX 7000 (Windows, ROCm): pip install torch torchvision --index-url https://rocm.nightlies.amd.com/v2/gfx110X-all/
.venv\Scripts\pip install torch torchvision
.venv\Scripts\pip install ultralytics SoccerNet pandas matplotlib
.venv\Scripts\python scripts\download.py data <SoccerNet NDA password>
# or: curl -L -C - -o test.zip https://huggingface.co/datasets/SoccerNet/SN-Tracking-2023/resolve/main/test.zip
# unzip test.zip
.venv\Scripts\python scripts\evaluate.py data\tracking\test results
.venv\Scripts\python scripts\make_report.py results
```

The dataset isn't included here. Download it from SoccerNet under their terms. If you resume an interrupted download, check the zip's SHA-256 against Hugging Face (`46b24873…6716`) or run `scripts\check_zip.py`.

## Results

1,470 frames (1 per second from 49 clips) containing 21,268 annotated people. Full numbers: [`results/tables.md`](results/tables.md), raw output: [`results/results.json`](results/results.json).

### Image size 1280

| Model | Params (M) | AP50 | AP75 | AP50-95 | Precision | Recall | F1 | FP / frame | ms / frame |
|---|---|---|---|---|---|---|---|---|---|
| YOLOv9-s | 7.32 | 86.5 | 51.7 | 50.2 | 85.0 | 88.4 | 86.7 | 2.25 | 45.0 |
| YOLOv10-s | 8.13 | 87.0 | 51.6 | 50.2 | 84.8 | 89.0 | 86.9 | 2.30 | 42.2 |
| YOLO11-s | 9.46 | 86.8 | 51.8 | 50.3 | 83.3 | 89.4 | 86.3 | 2.59 | **39.8** |
| YOLO12-s | 9.29 | **87.2** | **52.8** | 50.8 | 83.7 | 89.7 | 86.6 | 2.53 | 60.2 |
| YOLO26-s | 10.01 | **87.2** | **52.8** | **50.9** | **85.2** | **90.3** | **87.6** | 2.28 | 42.0 |

### Image size 640

| Model | AP50 | AP75 | AP50-95 | Precision | Recall | F1 | FP / frame | ms / frame |
|---|---|---|---|---|---|---|---|---|
| YOLOv9-s | 83.2 | 41.0 | 43.7 | 90.1 | 82.6 | 86.2 | 1.31 | 32.0 |
| YOLOv10-s | 83.8 | 41.3 | 43.8 | 90.4 | 81.3 | 85.6 | 1.24 | 23.6 |
| YOLO11-s | 84.3 | 43.7 | 45.4 | 89.1 | 85.0 | 87.0 | 1.50 | **23.4** |
| YOLO12-s | **85.2** | 44.9 | 46.2 | **91.4** | 82.3 | 86.6 | **1.11** | 27.5 |
| YOLO26-s | 85.0 | **46.0** | **46.7** | 90.8 | **85.5** | **88.0** | 1.26 | 23.9 |

![Accuracy at 1280](results/fig1_accuracy_1280.png)
![Recall by box height](results/fig2_recall_by_size.png)
![Accuracy vs speed](results/fig3_accuracy_vs_speed.png)

## Analysis

**1. At full resolution the five versions are almost tied.** At 1280 px, AP50 spans only 86.5–87.2 (0.7 points). Detecting a clearly visible person is a solved problem for every recent COCO-trained YOLO, so newer architectures add little here.

**2. YOLO26-s is the best all-round model.** It has the highest recall (90.3), F1 (87.6) and AP50-95 (50.9) at 1280 px, and the highest F1 (88.0) and AP50-95 (46.7) at 640 px, while running about as fast as YOLO11-s and YOLOv10-s (~42 ms at 1280, ~24 ms at 640).

**3. YOLO12-s matches YOLO26-s on accuracy but is the slowest.** Its attention blocks cost ~60 ms per frame at 1280 px (+43% vs YOLO26-s) for no accuracy gain. On this GPU and ROCm build it has the worst accuracy-per-millisecond.

**4. Downscaling to 640 px mainly hurts localisation, and newer models lose less.**

| Model | AP50 change | AP75 change | Recall change |
|---|---|---|---|
| YOLOv9-s | −3.3 | −10.7 | −5.8 |
| YOLOv10-s | −3.2 | −10.3 | −7.7 |
| YOLO11-s | −2.5 | −8.1 | −4.4 |
| YOLO12-s | −2.0 | −7.9 | −7.4 |
| YOLO26-s | −2.2 | −6.8 | −4.8 |

AP75 drops 3–4× more than AP50: at 640 px players still get found, but the boxes fit less tightly. Precision *rises* at 640 px (≈85 → ≈90) because fewer far-away people (coaches, fans, ball boys) are detected, and those count as false positives against the on-pitch-only labels.

**5. Small, distant players are the main weakness.** Recall for people under 50 px tall is only 38–47%, against 84–87% for 50–100 px and 92–93% above 100 px. This is also where the clearest generational gap appears: YOLOv9-s finds 38%, every newer version 46–47%. Only 304 of the 21,268 boxes are this small, so the effect on the overall score is minor, but it matters for wide camera views.

**6. Referees are detected least reliably** (84–86% recall vs 89–91% for players). One possible reason is that referees are often at the edge of play or partly hidden behind players. We did not check this.

**7. Box alignment, not detection, limits AP50-95.** All models reach ~87 AP50 but only ~50 AP50-95. The models find the players, but their boxes don't follow SoccerNet's annotation style precisely (for example, how tightly limbs are boxed). Fine-tuning on SoccerNet would fix most of this.

### Conclusion
For zero-shot player detection, **YOLO26-s** is the recommended choice: it is the most accurate at both resolutions and among the fastest. YOLO11-s is a close second on speed. Run at 1280 px if distant players matter; 640 px is ~1.7× faster with ~2–3 points lower AP50. The remaining gaps are small players and box tightness, and fine-tuning on the SoccerNet Tracking train split is the obvious next step.

### Limitations
- Zero-shot: COCO-pretrained weights, no training on SoccerNet. Only the "s" model size was tested.
- Labels cover only people on the pitch, so detections of staff and spectators count as false positives. Precision is underestimated.
- Frames sampled 1 second apart within a clip are correlated, so the effective sample size is smaller than 1,470.
- Latency is median end-to-end time per frame (including pre- and post-processing) on an AMD Radeon RX 7600 with a nightly ROCm PyTorch build, batch size 1. Other hardware may rank models differently.
- Single run, no confidence intervals. Differences under ~0.5 points should be treated as ties.
