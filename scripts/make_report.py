"""Build charts (PNG) and markdown tables from results/results.json.

Usage: python -I make_report.py <results_dir>
"""
import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
R = json.loads((out / "results.json").read_text())
MODELS = ["yolov9s", "yolov10s", "yolo11s", "yolo12s", "yolo26s"]
LABEL = {"yolov9s": "YOLOv9-s", "yolov10s": "YOLOv10-s", "yolo11s": "YOLO11-s", "yolo12s": "YOLO12-s", "yolo26s": "YOLO26-s"}
COLOR = dict(zip(MODELS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SIZES = sorted({r["imgsz"] for r in R}, reverse=True)
get = {(r["model"], r["imgsz"]): r for r in R}

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
})


def bars(ax, metric, imgsz, title, pct=True):
    vals = [get[(m, imgsz)][metric] for m in MODELS]
    x = range(len(MODELS))
    b = ax.bar(x, vals, width=0.62, color=[COLOR[m] for m in MODELS], edgecolor="white", linewidth=2)
    for rect, v in zip(b, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v, f"{v*100:.1f}" if pct else f"{v:.0f}",
                ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(list(x), [LABEL[m] for m in MODELS], fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    if pct:
        ax.set_ylim(0, min(1, max(vals) * 1.18))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")


# Fig 1: AP50 / AP50-95 / Recall at each image size
for imgsz in SIZES:
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    bars(axs[0], "AP50", imgsz, "AP@0.5")
    bars(axs[1], "AP50_95", imgsz, "AP@0.5:0.95")
    bars(axs[2], "recall@0.25", imgsz, "Recall (conf ≥ 0.25, IoU 0.5)")
    fig.suptitle(f"COCO-pretrained person detection (no fine-tuning) on SoccerNet Tracking test, image size {imgsz}", x=0.01, ha="left", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / f"fig1_accuracy_{imgsz}.png")
    plt.close(fig)

# Fig 2: recall by player box height (grouped bars, colour = model)
imgsz = SIZES[0]
bins = ["small (<50px)", "medium (50-100px)", "large (>100px)"]
fig, ax = plt.subplots(figsize=(10, 4.4))
w = 0.16
for i, m in enumerate(MODELS):
    vals = [get[(m, imgsz)]["recall_by_size"].get(s, 0) for s in bins]
    xs = [j + (i - 2) * w for j in range(len(bins))]
    ax.bar(xs, vals, width=w, color=COLOR[m], edgecolor="white", linewidth=2, label=LABEL[m])
    for xx, v in zip(xs, vals):
        ax.text(xx, v, f"{v*100:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
n = get[(MODELS[0], imgsz)]["gt_by_size"]
ax.set_xticks(range(len(bins)), [f"{s}\n{n.get(s,0):,} GT boxes" for s in bins])
ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.0f}%")
ax.set_ylim(0, 1.08)
ax.set_title(f"Recall by player box height (image size {imgsz}, conf ≥ 0.25)", loc="left", fontsize=12)
ax.legend(ncol=5, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=9)
fig.tight_layout()
fig.savefig(out / "fig2_recall_by_size.png")
plt.close(fig)

# Fig 3: accuracy vs latency, one line per model from 640 (hollow) to 1280 (filled)
fig, ax = plt.subplots(figsize=(8.5, 5))
ax.grid(True, axis="both")
for m in MODELS:
    pts = [(get[(m, s)]["ms_per_frame"], get[(m, s)]["AP50"]) for s in sorted(SIZES)]
    ax.plot(*zip(*pts), color=COLOR[m], linewidth=2, zorder=2)
    for s, (x, y) in zip(sorted(SIZES), pts):
        ax.scatter(x, y, s=70, zorder=3, color=COLOR[m] if s == max(SIZES) else "white",
                   edgecolor=COLOR[m], linewidth=2)
    ax.annotate(LABEL[m], pts[-1], xytext=(7, 0), textcoords="offset points", va="center", fontsize=9, color=INK)
ax.yaxis.set_major_formatter(lambda v, _: f"{v*100:.1f}%")
ax.set_xlabel("Latency per frame (ms, median of 3 rounds × 200 frames, excl. disk I/O)")
ax.set_ylabel("AP@0.5")
ax.set_title("Accuracy vs speed (hollow = 640 px, filled = 1280 px)", loc="left", fontsize=12)
fig.tight_layout()
fig.savefig(out / "fig3_accuracy_vs_speed.png")
plt.close(fig)

# Markdown tables
lines = []
for s in SIZES:
    lines += [f"### Image size {s}", "",
              "| Model | Params (M) | AP50 | AP75 | AP50-95 | Precision | Precision excl. unlabelled | Recall | F1 | FP / frame | FP with no labelled person | ms / frame |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in MODELS:
        r = get[(m, s)]
        lines.append(f"| {LABEL[m]} | {r['params_M']} | {r['AP50']*100:.1f} | {r['AP75']*100:.1f} | {r['AP50_95']*100:.1f} | "
                     f"{r['precision@0.25']*100:.1f} | {r['precision_excl_unlabelled@0.25']*100:.1f} | "
                     f"{r['recall@0.25']*100:.1f} | {r['F1@0.25']*100:.1f} | "
                     f"{r['FP_per_frame@0.25']} | {r['FP_unlabelled_share']*100:.0f}% | {r['ms_per_frame']} |")
    lines.append("")
s = SIZES[0]
roles = sorted(get[(MODELS[0], s)]["recall_by_role"])
lines += [f"### Recall by role (image size {s})", "", "| Model | " + " | ".join(roles) + " |", "|---" * (len(roles) + 1) + "|"]
for m in MODELS:
    rr = get[(m, s)]["recall_by_role"]
    lines.append(f"| {LABEL[m]} | " + " | ".join(f"{rr[k]*100:.1f}" for k in roles) + " |")
lines += ["", f"### Recall by box height (image size {s})", "", "| Model | " + " | ".join(bins) + " |", "|---" * 4 + "|"]
for m in MODELS:
    rs = get[(m, s)]["recall_by_size"]
    lines.append(f"| {LABEL[m]} | " + " | ".join(f"{rs.get(b,0)*100:.1f}" for b in bins) + " |")
r0 = R[0]
lines += ["", f"Frames: {r0['n_frames']}, GT boxes: {r0['n_gt']}, device: {r0.get('device','?')}"]
(out / "tables.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
