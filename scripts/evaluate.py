"""Evaluate COCO-pretrained YOLO models ('person' class, no fine-tuning) on SoccerNet Tracking GT.

Usage: python -I evaluate.py <tracking_split_dir> <results_dir> [--step 25] [--imgsz 1280 640]
"""
import argparse, configparser, json, time
from pathlib import Path

import numpy as np
import torch
from torchvision.ops import box_iou
from ultralytics import YOLO

MODELS = ["yolov9s.pt", "yolov10s.pt", "yolo11s.pt", "yolo12s.pt", "yolo26s.pt"]
IOU_THRS = np.linspace(0.5, 0.95, 10)


def load_clip(clip: Path):
    ini = configparser.ConfigParser()
    ini.read(clip / "gameinfo.ini")
    roles = {}
    for k, v in ini["Sequence"].items():
        if k.startswith("trackletid_"):
            roles[int(k.split("_")[1])] = v.split(";")[0].strip().lower()
    gt = {}
    for line in (clip / "gt" / "gt.txt").read_text().splitlines():
        f, tid, x, y, w, h = [float(t) for t in line.split(",")[:6]]
        role = roles.get(int(tid), "unknown")
        if "ball" in role:
            continue
        role = ("goalkeeper" if "goalkeeper" in role else "referee" if "referee" in role
                else "player" if "player" in role else "other")
        gt.setdefault(int(f), []).append((x, y, x + w, y + h, role))
    return gt


def ap_from_pr(tp, conf, n_gt):
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    order = np.argsort(-conf)
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    pts = np.linspace(0, 1, 101)
    idx = np.searchsorted(rec, pts, side="left")
    return float(np.mean([prec[i] if i < len(prec) else 0 for i in idx]))


def evaluate(model_name, frames, imgsz):
    model = YOLO(model_name)
    model.predict(frames[0][0], imgsz=imgsz, classes=[0], verbose=False)  # warm-up
    all_conf, all_tp = [], {t: [] for t in IOU_THRS}
    n_gt, times = 0, []
    op = {"tp": 0, "fp": 0, "fp_unlabelled": 0}  # operating point conf>=0.25, IoU 0.5
    role_hit, role_tot = {}, {}
    size_hit, size_tot = {}, {}
    for img, gts in frames:
        t0 = time.perf_counter()
        r = model.predict(img, imgsz=imgsz, classes=[0], conf=0.001, max_det=300, verbose=False)[0]
        times.append(time.perf_counter() - t0)
        pb = r.boxes.xyxy.cpu()
        pc = r.boxes.conf.cpu().numpy()
        gb = torch.tensor([g[:4] for g in gts], dtype=torch.float32)
        n_gt += len(gts)
        iou = box_iou(pb, gb).numpy() if len(pb) and len(gb) else np.zeros((len(pb), len(gb)))
        order = np.argsort(-pc)
        for t in IOU_THRS:
            used = np.zeros(len(gb), bool)
            tp = np.zeros(len(pb))
            for i in order:
                if not len(gb):
                    break
                cand = np.where(~used & (iou[i] >= t))[0]
                if len(cand):
                    j = cand[np.argmax(iou[i, cand])]
                    used[j] = True
                    tp[i] = 1
            all_tp[t].append(tp)
            if t == 0.5:
                # operating point + recall breakdowns at conf>=0.25
                used = np.zeros(len(gb), bool)
                for i in order:
                    if pc[i] < 0.25:
                        break
                    cand = np.where(~used & (iou[i] >= 0.5))[0] if len(gb) else []
                    if len(cand):
                        used[cand[np.argmax(iou[i, cand])]] = True
                        op["tp"] += 1
                    else:
                        op["fp"] += 1
                        # no overlap (IoU < 0.1) with any labelled person: most likely an unlabelled
                        # person (steward, spectator, staff) rather than a wrong box on a player
                        if not len(gb) or iou[i].max() < 0.1:
                            op["fp_unlabelled"] += 1
                for j, g in enumerate(gts):
                    h = g[3] - g[1]
                    sz = "small (<50px)" if h < 50 else "medium (50-100px)" if h < 100 else "large (>100px)"
                    role_tot[g[4]] = role_tot.get(g[4], 0) + 1
                    size_tot[sz] = size_tot.get(sz, 0) + 1
                    role_hit[g[4]] = role_hit.get(g[4], 0) + used[j]
                    size_hit[sz] = size_hit.get(sz, 0) + used[j]
        all_conf.append(pc)
    conf = np.concatenate(all_conf)
    aps = {t: ap_from_pr(np.concatenate(all_tp[t]), conf, n_gt) for t in IOU_THRS}
    p = op["tp"] / max(op["tp"] + op["fp"], 1)
    rc = op["tp"] / n_gt
    return {
        "model": model_name.replace(".pt", ""), "imgsz": imgsz,
        "params_M": round(sum(x.numel() for x in model.model.parameters()) / 1e6, 2),
        "AP50": round(aps[0.5], 4), "AP75": round(aps[0.75], 4),
        "AP50_95": round(float(np.mean(list(aps.values()))), 4),
        "precision@0.25": round(p, 4), "recall@0.25": round(rc, 4),
        "F1@0.25": round(2 * p * rc / max(p + rc, 1e-9), 4),
        "FP_per_frame@0.25": round(op["fp"] / len(frames), 2),
        "FP_unlabelled_share": round(op["fp_unlabelled"] / max(op["fp"], 1), 4),
        "precision_excl_unlabelled@0.25": round(op["tp"] / max(op["tp"] + op["fp"] - op["fp_unlabelled"], 1), 4),
        "ms_per_frame": round(1000 * float(np.median(times)), 1),
        "recall_by_role": {k: round(role_hit[k] / role_tot[k], 4) for k in role_tot},
        "recall_by_size": {k: round(size_hit[k] / size_tot[k], 4) for k in size_tot},
        "gt_by_size": size_tot, "n_frames": len(frames), "n_gt": n_gt,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--step", type=int, default=25)
    ap.add_argument("--imgsz", type=int, nargs="+", default=[1280, 640])
    a = ap.parse_args()
    frames = []
    for clip in sorted(p for p in a.split_dir.iterdir() if (p / "gt" / "gt.txt").exists()):
        gt = load_clip(clip)
        for f in sorted(gt)[:: a.step]:
            frames.append((str(clip / "img1" / f"{f:06d}.jpg"), gt[f]))
    print(f"{len(frames)} frames, {sum(len(g) for _, g in frames)} GT boxes", flush=True)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for imgsz in a.imgsz:
        for m in MODELS:
            res = evaluate(m, frames, imgsz)
            print(json.dumps(res), flush=True)
            results.append(res)
            (a.out_dir / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
