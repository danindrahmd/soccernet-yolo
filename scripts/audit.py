"""Audit: count 'other' GT boxes in the sample, and save annotated frames showing false positives.

Usage: python -I audit.py <tracking_split_dir> <out_dir>
"""
import configparser, sys
from pathlib import Path

import cv2
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

split, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

other_boxes, total, other_clips = 0, 0, []
frames = []
for clip in sorted(p for p in split.iterdir() if (p / "gt" / "gt.txt").exists()):
    ini = configparser.ConfigParser()
    ini.read(clip / "gameinfo.ini")
    roles = {int(k.split("_")[1]): v.split(";")[0].strip().lower()
             for k, v in ini["Sequence"].items() if k.startswith("trackletid_")}
    gt = {}
    for line in (clip / "gt" / "gt.txt").read_text().splitlines():
        f, tid, x, y, w, h = [float(t) for t in line.split(",")[:6]]
        role = roles.get(int(tid), "?")
        if "ball" in role:
            continue
        gt.setdefault(int(f), []).append((x, y, x + w, y + h, role))
    for f in sorted(gt)[::25]:
        total += len(gt[f])
        n = sum(1 for g in gt[f] if g[4] == "other")
        if n:
            other_boxes += n
            other_clips.append(clip.name)
        frames.append((clip, f, gt[f]))
print(f"'other' boxes in sample: {other_boxes} of {total} ({100*other_boxes/total:.2f}%), clips: {sorted(set(other_clips))}")

# False-positive inspection with YOLO26-s @1280, conf>=0.25
model = YOLO("yolo26s.pt")
fp_total, fp_small, fp_edge = 0, 0, 0
saved = 0
for i, (clip, f, gts) in enumerate(frames):
    img_path = clip / "img1" / f"{f:06d}.jpg"
    r = model.predict(str(img_path), imgsz=1280, classes=[0], conf=0.25, verbose=False)[0]
    pb, pc = r.boxes.xyxy.cpu(), r.boxes.conf.cpu()
    gb = torch.tensor([g[:4] for g in gts], dtype=torch.float32)
    iou = box_iou(pb, gb) if len(pb) else torch.zeros((0, len(gb)))
    used = set()
    fps = []
    for j in torch.argsort(-pc).tolist():
        cand = [(iou[j, k].item(), k) for k in range(len(gb)) if k not in used and iou[j, k] >= 0.5]
        if cand:
            used.add(max(cand)[1])
        else:
            fps.append(j)
    fp_total += len(fps)
    for j in fps:
        x1, y1, x2, y2 = pb[j].tolist()
        best = iou[j].max().item() if len(gb) else 0
        fp_small += (y2 - y1) < 50
        fp_edge += best >= 0.1  # overlaps a real player but below 0.5 IoU = poorly fitted box
    if fps and saved < 8 and i % 180 == 0:
        im = cv2.imread(str(img_path))
        for g in gts:
            cv2.rectangle(im, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 200, 0), 2)
        for j in fps:
            x1, y1, x2, y2 = map(int, pb[j].tolist())
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.imwrite(str(out / f"fp_{clip.name}_{f:06d}.jpg"), cv2.resize(im, (1280, 720)))
        saved += 1
print(f"FPs (YOLO26-s, 1280, conf>=0.25): {fp_total}; overlapping a GT box at 0.1<=IoU<0.5 (loose box / duplicate): {fp_edge} "
      f"({100*fp_edge/fp_total:.0f}%); no overlap with any GT (unlabelled people, e.g. off-pitch): {fp_total-fp_edge} "
      f"({100*(fp_total-fp_edge)/fp_total:.0f}%); FP boxes under 50 px tall: {fp_small}")
