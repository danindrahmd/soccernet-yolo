"""Per clip: which label-frame offset (-2..+2) best matches YOLO26-s detections on image frame f?

Usage: python -I check_offset_per_clip.py <tracking_split_dir> <out_json>
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from evaluate import load_clip

split, out = Path(sys.argv[1]), Path(sys.argv[2])
model = YOLO("yolo26s.pt")
OFFS = range(-2, 3)


def n_found(pb, gts):
    if not len(gts) or not len(pb):
        return 0
    iou = box_iou(pb, torch.tensor([g[:4] for g in gts], dtype=torch.float32)).numpy()
    found = np.zeros(iou.shape[1], bool)
    for i in range(len(pb)):
        cand = np.where(~found & (iou[i] >= 0.5))[0]
        if len(cand):
            found[cand[np.argmax(iou[i, cand])]] = True
    return int(found.sum())


report = {}
for clip in sorted(p for p in split.iterdir() if (p / "gt" / "gt.txt").exists()):
    gt = load_clip(clip)
    fr = [f for f in sorted(gt)[2:-2:25]]  # same 1-fps grid, away from clip edges
    hits = {d: 0 for d in OFFS}; tot = {d: 0 for d in OFFS}
    for f in fr:
        pb = model.predict(str(clip / "img1" / f"{f:06d}.jpg"), imgsz=1280, classes=[0], conf=0.25, verbose=False)[0].boxes.xyxy.cpu()
        for d in OFFS:
            if f + d in gt:
                hits[d] += n_found(pb, gt[f + d]); tot[d] += len(gt[f + d])
    rec = {d: hits[d] / tot[d] for d in OFFS}
    best = max(rec, key=rec.get)
    report[clip.name] = {"best_offset": best, "recall_at_0": round(rec[0], 4), "recall_at_best": round(rec[best], 4),
                         "recall_by_offset": {str(d): round(rec[d], 4) for d in OFFS}}
    print(f"{clip.name}: best {best:+d}  recall@0 {100*rec[0]:.1f}%  recall@best {100*rec[best]:.1f}%", flush=True)

from collections import Counter
c = Counter(v["best_offset"] for v in report.values())
print("clips by best offset:", dict(sorted(c.items())))
gain = [v["recall_at_best"] - v["recall_at_0"] for v in report.values() if v["best_offset"] != 0]
print(f"clips where a non-zero offset is better by >2 points: {sum(g > 0.02 for g in gain)}")
out.write_text(json.dumps(report, indent=2))
