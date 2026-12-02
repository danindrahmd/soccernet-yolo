"""Speed benchmark: images preloaded in memory, models interleaved, several rounds, median latency.

Reports end-to-end model.predict() time per frame (pre-processing + inference + NMS/post-processing),
batch size 1, excluding disk I/O. Merges results into results.json as "ms_per_frame" and keeps
the spread across rounds as "ms_per_frame_rounds".

Usage: python -I benchmark_speed.py <tracking_split_dir> <results_dir> [--frames 200] [--rounds 3]
"""
import argparse, json, statistics, time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

MODELS = ["yolov9s", "yolov10s", "yolo11s", "yolo12s", "yolo26s"]

ap = argparse.ArgumentParser()
ap.add_argument("split_dir", type=Path)
ap.add_argument("out_dir", type=Path)
ap.add_argument("--frames", type=int, default=200)
ap.add_argument("--rounds", type=int, default=3)
a = ap.parse_args()

paths = sorted(a.split_dir.glob("*/img1/*.jpg"))
step = max(1, len(paths) // a.frames)
imgs = [cv2.imread(str(p)) for p in paths[::step][: a.frames]]
models = {m: YOLO(f"{m}.pt") for m in MODELS}
sync = torch.cuda.synchronize if torch.cuda.is_available() else (lambda: None)

res_path = a.out_dir / "results.json"
results = json.loads(res_path.read_text())
for imgsz in (1280, 640):
    for m in models.values():  # warm-up every model at this size
        for im in imgs[:20]:
            m.predict(im, imgsz=imgsz, classes=[0], verbose=False)
    rounds = {k: [] for k in MODELS}
    for rnd in range(a.rounds):
        order = MODELS if rnd % 2 == 0 else MODELS[::-1]  # alternate order to cancel drift
        for k in order:
            times = []
            for im in imgs:
                sync(); t0 = time.perf_counter()
                models[k].predict(im, imgsz=imgsz, classes=[0], verbose=False)
                sync(); times.append(1000 * (time.perf_counter() - t0))
            rounds[k].append(statistics.median(times))
    for k in MODELS:
        med = round(statistics.median(rounds[k]), 1)
        print(f"{k} @{imgsz}: {med} ms (rounds: {[round(x, 1) for x in rounds[k]]})", flush=True)
        for r in results:
            if r["model"] == k and r["imgsz"] == imgsz:
                r["ms_per_frame"] = med
                r["ms_per_frame_rounds"] = [round(x, 1) for x in rounds[k]]
res_path.write_text(json.dumps(results, indent=2))
