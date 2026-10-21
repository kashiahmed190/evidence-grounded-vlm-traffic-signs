#!/usr/bin/env python3
"""Qualitative figure (double column): typical predictions (top row) and failures (bottom row).
Green solid = ground-truth visible region, blue dashed = predicted visible region, red dotted = predicted occluder.
Selection is deterministic: top row = one test image per sign class at levels 20/40/60/80 closest to the median IoU;
bottom row = predicted crops that were classified wrongly, ordered by lowest purity.

  python make_qualitative.py --dataset dataset --results results --out OUT [--tag-seed 0]
"""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=4)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p)]
rq = {r["image_path"]: r for r in rd(os.path.join(a.results, "rq3_rq4_rq5_per_image.jsonl"))}
gp = rd(os.path.join(a.results, "grounding_predictions_test_joint.jsonl"))
vis = {r["image_path"]: r for r in gp if r["task"] == "localize_visible"}
occ = {r["image_path"]: r for r in gp if r["task"] == "localize_occluder"}
plt.rcParams.update({"font.family": "STIXGeneral", "font.size": 7, "pdf.fonttype": 42})


def tick(ok):
    return "✓" if ok else "✗"


def draw(ax, path):
    img = Image.open(os.path.join(a.dataset, path)).convert("RGB")
    w, h = img.size
    ax.imshow(img); ax.set_xticks([]); ax.set_yticks([])
    def rect(b, **kw):
        if b:
            ax.add_patch(Rectangle((b[0] / 1000 * w, b[1] / 1000 * h), (b[2] - b[0]) / 1000 * w, (b[3] - b[1]) / 1000 * h, fill=False, lw=1.3, **kw))
    rect(vis[path]["gt_box"], ec="#1baf7a", ls="-")
    rect(occ[path].get("pred_box"), ec="#e34948", ls=":")
    rect(vis[path]["pred_box"], ec="#2a78d6", ls="--")
    r = rq[path]
    c = r["cond"]
    ax.set_title(f"{r['category']}, {r['occlusion_level']}%\nfull {tick(c['full']['correct'])}  GT crop {tick(c['gt_crop']['correct'])}  "
                 f"pred {tick(c['pred_crop']['correct'])}  purity {100 * (r['purity'] or 0):.0f}%", fontsize=6.5)


# top row: median-IoU examples, four classes
picks = []
cats = ["crosswalk", "speedlimit", "stop", "trafficlight"]
levels = ["20", "40", "60", "80"]
med = np.median([v["iou"] for v in vis.values()])
for cat, lv in zip(cats, levels):
    cand = [p for p, r in rq.items() if r["category"] == cat and r["occlusion_level"] == lv and p in vis and p in occ]
    if not cand:   # fall back to any occluded level of this class
        cand = [p for p, r in rq.items() if r["category"] == cat and r["occlusion_level"] != "0" and p in vis and p in occ]
    cand.sort(key=lambda p: (abs(vis[p]["iou"] - med), p))
    picks.append(cand[0])
# bottom row: wrong predicted-crop classification with the lowest purity (one per class where possible)
bad = [p for p, r in rq.items() if r["cond"]["pred_crop"]["correct"] is False and r["purity"] is not None and p in vis and p in occ]
bad.sort(key=lambda p: (rq[p]["purity"], p))
fails, seen = [], set()
for p in bad:
    if rq[p]["category"] not in seen:
        fails.append(p); seen.add(rq[p]["category"])
    if len(fails) == a.n:
        break
fig, axs = plt.subplots(2, a.n, figsize=(7.16, 3.9))
for ax, p in zip(axs[0], picks):
    draw(ax, p)
for ax, p in zip(axs[1], fails):
    draw(ax, p)
for ax in axs.ravel():
    if not ax.has_data():
        ax.axis("off")
axs[0][0].set_ylabel("typical", fontsize=8); axs[1][0].set_ylabel("failures", fontsize=8)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color="#1baf7a"), Line2D([], [], color="#2a78d6", ls="--"), Line2D([], [], color="#e34948", ls=":")],
           ["ground-truth visible region", "predicted visible region", "predicted occluder"], loc="lower center", ncol=3, frameon=False, fontsize=7)
fig.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(os.path.join(a.out, "fig_qualitative.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(a.out, "fig_qualitative.png"), dpi=200, bbox_inches="tight")
print("wrote fig_qualitative; picks:", picks, "failures:", fails)
