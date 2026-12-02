"""Check frame/label alignment: does YOLO26-s match the labels of frame f better than f-1 or f+1?

If the image->label pairing were off by one frame, recall against a neighbouring frame's labels would be
higher than against frame f. Also reports how often a missed label has a detection right next to it
(0.1 <= IoU < 0.5), i.e. a box on the person that is offset from the label.

Usage: python -I check_alignment.py <tracking_split_dir> [specific clip:frame ...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from evaluate import load_clip

split = Path(sys.argv[1])
model = YOLO("yolo26s.pt")


def recall(pb, gts):
    if not len(gts) or not len(pb):
        return 0, len(gts), 0
    gb = torch.tensor([g[:4] for g in gts], dtype=torch.float32)
    iou = box_iou(pb, gb).numpy()
    found = np.zeros(len(gb), bool)
    for i in range(len(pb)):
        cand = np.where(~found & (iou[i] >= 0.5))[0]
        if len(cand):
            found[cand[np.argmax(iou[i, cand])]] = True
    near = int(((~found) & (iou.max(0) >= 0.1)).sum())
    return int(found.sum()), len(gb), near


tot = {-1: [0, 0], 0: [0, 0], 1: [0, 0]}
missed, near_total = 0, 0
clips = sorted(p for p in split.iterdir() if (p / "gt" / "gt.txt").exists())
for clip in clips:
    gt = load_clip(clip)
    for f in sorted(gt)[::125]:  # 6 frames per clip
        r = model.predict(str(clip / "img1" / f"{f:06d}.jpg"), imgsz=1280, classes=[0], conf=0.25, verbose=False)[0]
        pb = r.boxes.xyxy.cpu()
        for d in (-1, 0, 1):
            if f + d in gt:
                fnd, n, near = recall(pb, gt[f + d])
                tot[d][0] += fnd; tot[d][1] += n
                if d == 0:
                    missed += n - fnd; near_total += near
for d in (-1, 0, 1):
    print(f"labels of frame f{d:+d}: recall {100*tot[d][0]/tot[d][1]:.2f}%")
print(f"missed labels with a detection right next to them (0.1<=IoU<0.5): {near_total} of {missed} ({100*near_total/max(missed,1):.0f}%)")

for spec in sys.argv[2:]:
    name, f = spec.split(":"); f = int(f)
    gt = load_clip(split / name)
    r = model.predict(str(split / name / "img1" / f"{f:06d}.jpg"), imgsz=1280, classes=[0], conf=0.25, verbose=False)[0]
    pb = r.boxes.xyxy.cpu()
    res = {d: recall(pb, gt[f + d])[:2] for d in range(-5, 6) if f + d in gt}
    best = max(res, key=lambda d: res[d][0])
    print(f"{name} frame {f}: found with labels of f: {res[0][0]}/{res[0][1]}; best offset {best:+d}: {res[best][0]}/{res[best][1]}")
