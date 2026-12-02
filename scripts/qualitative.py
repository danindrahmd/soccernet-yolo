"""Qualitative comparison: oldest (YOLOv9-s) vs newest (YOLO26-s) on four kinds of hard frame.

Picks frames automatically from the same 1-fps sample used in evaluate.py, using YOLO26-s
predictions at 1280 px and conf >= 0.25:
  crowded     - most pairs of labelled people overlapping each other (occlusion)
  distant     - most labelled people under 50 px tall
  unlabelled  - most detections that overlap no labelled person (stewards, spectators, staff)
  missed      - most labelled people YOLO26-s fails to find
Each figure: left = YOLOv9-s, right = YOLO26-s. Green = correct, red = false positive,
yellow = missed labelled person. Crowded and distant cases are cropped to the area of interest.

Usage: python -I qualitative.py <tracking_split_dir> <out_dir>
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

from evaluate import load_clip

GREEN, RED, YELLOW, WHITE, BLACK = (60, 190, 60), (40, 40, 230), (0, 215, 255), (255, 255, 255), (0, 0, 0)


def match(pred_boxes, pred_conf, gt_boxes):
    """Greedy match by confidence at IoU >= 0.5. Returns (tp flags per pred, found flags per GT, IoU matrix)."""
    tp = np.zeros(len(pred_boxes), bool)
    found = np.zeros(len(gt_boxes), bool)
    if not len(pred_boxes) or not len(gt_boxes):
        return tp, found, np.zeros((len(pred_boxes), len(gt_boxes)))
    iou = box_iou(torch.as_tensor(pred_boxes), torch.as_tensor(gt_boxes)).numpy()
    for i in np.argsort(-pred_conf):
        cand = np.where(~found & (iou[i] >= 0.5))[0]
        if len(cand):
            found[cand[np.argmax(iou[i, cand])]] = True
            tp[i] = True
    return tp, found, iou


def predict(model, img_path):
    r = model.predict(str(img_path), imgsz=1280, classes=[0], conf=0.25, verbose=False)[0]
    return r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()


def draw(img, gt_boxes, pb, pc, label):
    im = img.copy()
    tp, found, _ = match(pb, pc, gt_boxes)
    for g, f in zip(gt_boxes, found):
        if not f:
            cv2.rectangle(im, tuple(map(int, g[:2])), tuple(map(int, g[2:])), YELLOW, 3)
    for b, t in zip(pb, tp):
        cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), GREEN if t else RED, 2 if t else 3)
    text = f"{label}: {tp.sum()} correct, {(~tp).sum()} false, {(~found).sum()} missed of {len(gt_boxes)}"
    return im, text


def crop_region(boxes, w, h, pad=120):
    x1, y1 = boxes[:, 0].min() - pad, boxes[:, 1].min() - pad
    x2, y2 = boxes[:, 2].max() + pad, boxes[:, 3].max() + pad
    cw = max(x2 - x1, (y2 - y1) * 16 / 9, 640)
    ch = cw * 9 / 16
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1 = int(np.clip(cx - cw / 2, 0, w - cw)); y1 = int(np.clip(cy - ch / 2, 0, h - ch))
    return x1, y1, int(min(cw, w)), int(min(ch, h))


def panel(im, text, region, width=960):
    x, y, cw, ch = region
    im = cv2.resize(im[y:y + ch, x:x + cw], (width, int(width * ch / cw)))
    bar = np.full((44, width, 3), 255, np.uint8)
    cv2.putText(bar, text, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, BLACK, 1, cv2.LINE_AA)
    return np.vstack([bar, im])


def main():
    split, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for clip in sorted(p for p in split.iterdir() if (p / "gt" / "gt.txt").exists()):
        gt = load_clip(clip)
        for f in sorted(gt)[::25]:
            frames.append((clip, f, gt[f]))

    new, old = YOLO("yolo26s.pt"), YOLO("yolov9s.pt")
    scores = {k: [] for k in ("crowded", "distant", "unlabelled", "missed")}
    for idx, (clip, f, gts) in enumerate(frames):
        gb = np.array([g[:4] for g in gts], np.float32)
        pb, pc = predict(new, clip / "img1" / f"{f:06d}.jpg")
        tp, found, iou = match(pb, pc, gb)
        gg = box_iou(torch.as_tensor(gb), torch.as_tensor(gb)).numpy()
        scores["crowded"].append(int(((gg > 0.2).sum() - len(gb)) // 2))
        scores["distant"].append(int(((gb[:, 3] - gb[:, 1]) < 50).sum()))
        scores["unlabelled"].append(int(sum(1 for i in range(len(pb)) if not tp[i] and (not len(gb) or iou[i].max() < 0.1))))
        scores["missed"].append(int((~found).sum()))

    used_clips, picks = set(), {}
    for case, s in scores.items():
        for idx in np.argsort(-np.array(s), kind="stable"):
            if frames[idx][0].name not in used_clips:
                picks[case] = idx
                used_clips.add(frames[idx][0].name)
                break

    for case, idx in picks.items():
        clip, f, gts = frames[idx]
        img_path = clip / "img1" / f"{f:06d}.jpg"
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gb = np.array([g[:4] for g in gts], np.float32)
        if case == "crowded":
            gg = box_iou(torch.as_tensor(gb), torch.as_tensor(gb)).numpy()
            np.fill_diagonal(gg, 0)
            region = crop_region(gb[(gg > 0.2).any(1)], w, h)
        elif case == "distant":
            region = crop_region(gb[(gb[:, 3] - gb[:, 1]) < 50], w, h)
        else:
            region = (0, 0, w, h)
        panels = []
        for name, model in (("YOLOv9-s", old), ("YOLO26-s", new)):
            pb, pc = predict(model, img_path)
            im, text = draw(img, gb, pb, pc, name)
            panels.append(panel(im, text, region))
        fig = np.hstack([panels[0], np.full((panels[0].shape[0], 8, 3), 255, np.uint8), panels[1]])
        cv2.imwrite(str(out / f"{case}.jpg"), fig, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"{case}: {clip.name} frame {f} (score {scores[case][idx]})")


if __name__ == "__main__":
    main()
