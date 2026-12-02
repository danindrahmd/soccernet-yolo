# YOLO player detection on SoccerNet Tracking

Zero-shot comparison of the 5 latest YOLO versions (YOLOv9, YOLOv10, YOLO11, YOLO12, YOLO26, all "s" size, COCO-pretrained `person` class) for detecting football players on the pitch, evaluated on the [SoccerNet](https://www.soccer-net.org/data) **Tracking** test split (49 clips, 1080p).

## Method
- Sample every 75th frame (1 frame per 3 s) of each clip.
- Ground truth: players, goalkeepers, referees (ball excluded).
- Metrics: AP50, AP75, AP50-95, precision / recall / F1 at conf 0.25, false positives per frame, recall by role and by box height, CPU latency.
- Each model runs at image size 1280 and 640.

## Reproduce
```
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install ultralytics SoccerNet pandas matplotlib
.venv\Scripts\python scripts\download.py data <SoccerNet NDA password>
# unzip data\tracking\test.zip
.venv\Scripts\python scripts\evaluate.py data\tracking\test results
```

The dataset isn't included here. Download it from SoccerNet under their terms.

## Results
See `results/` (to be added once the evaluation finishes).
