#!/usr/bin/env python3
"""Intervention (counterfactual) controls: does the answer depend on the region the model LOCATED?

For every occluded test image (levels 10-80; level 0 is excluded because the visible box is the whole image),
using the model's own predicted visible box B (from the rq3_rq4_rq5 per-image file of the same seed), classify:

  pred_crop        crop to B                                         (reference, as in the paper)
  rand_crop        crop to a box of the SAME width/height as B at a random position (may contain occluder)
  rand_clean_crop  same-size box at a random position that is >= 95% unoccluded (if one exists)
  mask_pred        full image with B painted grey (evidence the model located is REMOVED)
  mask_rand        full image with a same-size random box painted grey (same amount removed, elsewhere)
  full             full image (reference)

Reading: if the model relies on the evidence it located, pred_crop >> rand_crop and mask_pred << mask_rand.
If rand_clean_crop is about as good as pred_crop, any clean sign region would do, so the claim is weaker.
Paired differences use a sign-level bootstrap (B=1000), as in the paper.

  python run_intervention.py --code-dir src --adapter-dir .../qwen2vl_joint_lora_seed0/epoch_3 \
     --per-image results/rq3_rq4_rq5_per_image.jsonl --out-dir OUT --tag _seed0
"""
import argparse, json, os, sys
import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--adapter-dir", required=True)
ap.add_argument("--per-image", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--tag", default="")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--bootstrap", type=int, default=1000)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
sys.path.insert(0, a.code_dir)
import eval_rq3_rq4_rq5 as ev

CONDS = ["full", "pred_crop", "rand_crop", "rand_clean_crop", "mask_pred", "mask_rand"]
CATS = ev.CATEGORIES

pred = {}
for line in open(a.per_image):
    r = json.loads(line)
    pred[r["image_path"]] = r
recs = [r for r in json.load(open(ev.METADATA_PATH)) if r["split"] == "test" and r["occlusion_level"] != "0"]
if a.limit:
    recs = recs[:a.limit]
print(f"{len(recs)} occluded test images")


def rand_box(w, h, bw, bh, rng):
    return [int(rng.randint(0, w - bw + 1)), int(rng.randint(0, h - bh + 1))]


imgs = {c: [] for c in CONDS if c != "full"}
keep, rows = [], []
full_imgs = []
for i, rec in enumerate(recs):
    p = pred[rec["image_path"]]
    img = Image.open(os.path.join(ev.DATASET_ROOT, rec["image_path"])).convert("RGB")
    w, h = img.size
    box = p.get("pred_box")
    px = ev.box1000_to_pixels(box, w, h) if box else None
    if px is None:                       # no usable box (never happens in the paper's runs) -> skip
        continue
    bw, bh = px[2] - px[0], px[3] - px[1]
    mp = os.path.join(ev.DATASET_ROOT, "occ_masks", rec["occlusion_level"], rec["category"], os.path.basename(rec["image_path"]))
    mask = np.array(Image.open(mp).convert("L")) > 0
    rng = np.random.RandomState(a.seed * 1000003 + i)
    rx, ry = rand_box(w, h, bw, bh, rng)
    clean = None
    for _ in range(300):
        cx, cy = rand_box(w, h, bw, bh, rng)
        if 1.0 - mask[cy:cy + bh, cx:cx + bw].mean() >= 0.95:
            clean = (cx, cy); break
    full_imgs.append(img)
    imgs["pred_crop"].append(img.crop(tuple(px)))
    imgs["rand_crop"].append(img.crop((rx, ry, rx + bw, ry + bh)))
    imgs["rand_clean_crop"].append(img.crop((clean[0], clean[1], clean[0] + bw, clean[1] + bh)) if clean else None)
    for name, (x, y) in (("mask_pred", (px[0], px[1])), ("mask_rand", (rx, ry))):
        arr = np.array(img).copy()
        arr[y:y + bh, x:x + bw] = ev.GREY
        imgs[name].append(Image.fromarray(arr))
    keep.append(rec)
    rows.append({"image_path": rec["image_path"], "base_image_id": rec["base_image_id"], "category": rec["category"],
                 "occlusion_level": rec["occlusion_level"], "box_area": bw * bh / float(w * h),
                 "pred_purity": p.get("purity"),
                 "rand_purity": float(1.0 - mask[ry:ry + bh, rx:rx + bw].mean()), "cond": {}})

gen = ev.make_generator(a.adapter_dir, a.batch_size)


def classify(cond, images):
    idx = [j for j, im in enumerate(images) if im is not None]
    outs = gen([images[j] for j in idx], ev.Q_CLASSIFY, 16, f"classify [{cond}]")
    for j, raw in zip(idx, outs):
        pr = ev.parse_class(raw)
        rows[j]["cond"][cond] = {"pred": pr, "correct": pr == rows[j]["category"]}


classify("full", full_imgs)
for c in CONDS[1:]:
    classify(c, imgs[c])

# ---------------- statistics (bootstrap over signs) ----------------
signs = sorted({r["base_image_id"] for r in rows})
sidx = {s: k for k, s in enumerate(signs)}
rng = np.random.RandomState(0)
boot = rng.randint(0, len(signs), size=(a.bootstrap, len(signs)))


def per_sign(cond, sel, ref=None):
    """correct / total per sign for rows in `sel` that have `cond` (and `ref` if given)."""
    c, t = np.zeros(len(signs)), np.zeros(len(signs))
    for r in sel:
        if cond not in r["cond"] or (ref and ref not in r["cond"]):
            continue
        k = sidx[r["base_image_id"]]
        t[k] += 1
        c[k] += (r["cond"][cond]["correct"] - (r["cond"][ref]["correct"] if ref else 0))
    return c, t


def est(cond, sel, ref=None):
    c, t = per_sign(cond, sel, ref)
    if t.sum() == 0:
        return None
    pt = c.sum() / t.sum()
    bs = np.array([c[b].sum() / max(t[b].sum(), 1) for b in boot])
    return {"est": float(pt), "lo": float(np.percentile(bs, 2.5)), "hi": float(np.percentile(bs, 97.5)), "n": int(t.sum())}


summary = {"n_images": len(rows), "n_signs": len(signs), "levels": "10-80", "accuracy": {}, "paired_vs_pred_crop": {},
           "by_level": {}, "mean_purity": {"pred_crop": float(np.mean([r["pred_purity"] for r in rows if r["pred_purity"] is not None])),
                                            "rand_crop": float(np.mean([r["rand_purity"] for r in rows]))}}
print("\ncondition           accuracy [95% CI]            n")
for c in CONDS:
    e = est(c, rows)
    summary["accuracy"][c] = e
    print(f"{c:<18} {100*e['est']:5.1f}% [{100*e['lo']:.1f}, {100*e['hi']:.1f}]   n={e['n']}")
print("\npaired difference vs pred_crop (points; both conditions available)")
for c in CONDS:
    if c == "pred_crop":
        continue
    d = est(c, rows, ref="pred_crop")
    summary["paired_vs_pred_crop"][c] = d
    print(f"{c:<18} {100*d['est']:+5.1f} [{100*d['lo']:+.1f}, {100*d['hi']:+.1f}]")
for lv in sorted({r["occlusion_level"] for r in rows}, key=int):
    sel = [r for r in rows if r["occlusion_level"] == lv]
    summary["by_level"][lv] = {c: (est(c, sel) or {}).get("est") for c in CONDS}
os.makedirs(a.out_dir, exist_ok=True)
json.dump(summary, open(os.path.join(a.out_dir, f"intervention_summary{a.tag}.json"), "w"), indent=2)
with open(os.path.join(a.out_dir, f"intervention_per_image{a.tag}.jsonl"), "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
print("saved to", a.out_dir)
