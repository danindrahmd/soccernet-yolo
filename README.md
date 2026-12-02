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
```

The dataset isn't included here. Download it from SoccerNet under their terms.

## Results
See `results/` (to be added once the evaluation finishes).
