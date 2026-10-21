"""
eval_rq3_rq4_rq5.py

Evaluates RQ3, RQ4 and RQ5 with the SAME single model (Qwen2-VL + the joint LoRA
adapter). One classification question is used for every image condition, so the only
thing that changes between conditions is the evidence in the image.

CONDITIONS (all on the 2,241 held-out test images, 249 signs x 9 occlusion levels)
  full             original image                                   reference / upper bound
  gt_crop          crop to the GROUND-TRUTH largest visible rectangle   RQ3
  pred_crop        crop to the model's OWN predicted visible box        RQ4
                   (stage 1: the model predicts the box; stage 2: it classifies the crop;
                    "no usable box" counts as a failure, never silently falls back)
  occluder_masked  occluder pixels greyed out, ALL other pixels kept    exploratory (not trained on)
  foliage_only     ONLY the occluder pixels kept, rest grey             CONTROL: no sign pixels
  blank_*          uniform grey / black / white image                   CONTROL: the model's prior

ANALYSIS PLAN (fixed before any result was seen)
  * Metrics: accuracy and balanced accuracy (mean of the 4 per-category accuracies).
  * Uncertainty: 95% percentile bootstrap that resamples SIGNS (not images), because the
    9 occlusion levels of one sign are correlated.
  * Reference for "chance": a real condition must beat the majority-class rate on the same
    images (not 25%). For the CONTROLS the yardstick is balanced accuracy versus 25%: an image
    that carries no sign evidence is answered with one constant class, and a constant answer
    scores exactly 25% balanced accuracy (and below the majority rate if the class is a minority).
  * RQ5 x-axis: the area of the crop actually given to the model (fraction of the image),
    in 10 bins of width 0.1.
  * RQ5 threshold: walking down from the largest-area bin, the lowest bin that is still part
    of an unbroken run with accuracy >= 0.9 x that category's full-image accuracy. Bins with
    fewer than 10 images are not evaluated. If the run reaches the lowest evaluated bin the
    threshold is reported as censored ("at or below").

Usage:
    python eval_rq3_rq4_rq5.py --limit 60            # smoke test
    nohup python -u eval_rq3_rq4_rq5.py > ../logs/eval_rq3_rq4_rq5.txt 2>&1 &
"""

import os
os.environ["USE_TF"] = "0"

import re
import json
import random
import argparse
import warnings
from collections import Counter

import numpy as np
from PIL import Image
from tqdm import tqdm

MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
METADATA_PATH = os.path.join(DATASET_ROOT, "consolidated_metadata.json")
DEFAULT_ADAPTER = os.path.join(os.environ.get("MLWA_RESULTS_ROOT", "results"), "qwen2vl_joint_lora_seed0/epoch_3")
DEFAULT_OUT_DIR = os.environ.get("MLWA_RESULTS_ROOT", "results")

# must match the training questions exactly
Q_CLASSIFY = "What type of road sign is shown?"
Q_VISIBLE = "Locate the largest unoccluded region of the sign in this image."

CATEGORIES = ["crosswalk", "speedlimit", "stop", "trafficlight"]
LEVELS = ["0"] + [str(x) for x in range(10, 90, 10)]
GREY = 128
N_BINS = 10
MIN_BIN_N = 10
THRESHOLD_FRACTION = 0.9
BLANKS = {"blank_gray": (128, 128, 128), "blank_black": (0, 0, 0), "blank_white": (255, 255, 255)}
COND_ORDER = ["full", "gt_crop", "pred_crop", "occluder_masked", "foliage_only",
              "blank_gray", "blank_black", "blank_white"]
BOX_RE = re.compile(r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>")


# ============================================================
# Pure helpers
# ============================================================
def parse_box(text):
    m = BOX_RE.search(text)
    return [int(g) for g in m.groups()] if m else None


def parse_class(text):
    return text.split("<|im_end|>")[0].replace("<|endoftext|>", "").strip().lower()


def box1000_to_pixels(box, w, h):
    x1, y1 = int(round(box[0] / 1000 * w)), int(round(box[1] / 1000 * h))
    x2, y2 = int(round(box[2] / 1000 * w)), int(round(box[3] / 1000 * h))
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def pixel_purity(box_px, mask):
    x1, y1, x2, y2 = box_px
    return float(1.0 - (mask[y1:y2, x1:x2] > 0).mean())


def foliage_only(img, mask):
    arr = np.full((img.height, img.width, 3), GREY, dtype=np.uint8)
    src = np.array(img)
    arr[mask] = src[mask]
    return Image.fromarray(arr)


def occluder_masked(img, mask):
    arr = np.array(img).copy()
    arr[mask] = GREY
    return Image.fromarray(arr)


def visible_area_fraction(rec):
    x1, y1, x2, y2 = rec["visible_bbox"]
    return (x2 - x1) * (y2 - y1) / float(rec["width"] * rec["height"])


def bin_of(area):
    return None if area is None else min(int(area * N_BINS), N_BINS - 1)


def nz(v):
    """numpy/nan -> JSON-friendly python value."""
    if v is None:
        return None
    v = float(v)
    return None if np.isnan(v) else v


# ============================================================
# Bootstrap over signs
# ============================================================
def build_counts(rows, cond, key_fn, signs):
    sign_idx = {s: i for i, s in enumerate(signs)}
    keys, kidx = [], {}
    for r in rows:
        if cond not in r["cond"]:
            continue
        k = key_fn(r)
        if k is not None and k not in kidx:
            kidx[k] = len(keys)
            keys.append(k)
    correct = np.zeros((len(keys), len(signs)), dtype=np.float64)
    total = np.zeros_like(correct)
    for r in rows:
        if cond not in r["cond"]:
            continue
        k = key_fn(r)
        if k is None:
            continue
        g, s = kidx[k], sign_idx[r["base_image_id"]]
        total[g, s] += 1
        correct[g, s] += 1.0 if r["cond"][cond]["correct"] else 0.0
    return keys, correct, total


def bootstrap(correct, total, B, seed):
    """Resample signs with replacement. Returns point(G), lo(G), hi(G), acc_boot(G,B)."""
    G, S = correct.shape
    idx = np.random.default_rng(seed).integers(0, S, size=(B, S))
    c = correct[:, idx].sum(axis=2)
    t = total[:, idx].sum(axis=2)
    tt = total.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        acc = c / t
        point = np.where(tt > 0, correct.sum(axis=1) / np.where(tt > 0, tt, 1), np.nan)
        lo = np.nanpercentile(acc, 2.5, axis=1)
        hi = np.nanpercentile(acc, 97.5, axis=1)
    return point, lo, hi, acc


def balanced(point, acc_boot):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        p = float(np.nanmean(point))
        b = np.nanmean(acc_boot, axis=0)
        lo, hi = np.nanpercentile(b, [2.5, 97.5])
    return p, float(lo), float(hi)


def paired_diff(rows, cond_a, cond_b, signs, B, seed):
    """acc(cond_b) - acc(cond_a) on rows that have both, with a paired sign-bootstrap CI."""
    both = [r for r in rows if cond_a in r["cond"] and cond_b in r["cond"]]
    if not both:
        return None
    _, ca, ta = build_counts(both, cond_a, lambda r: "all", signs)
    _, cb, tb = build_counts(both, cond_b, lambda r: "all", signs)
    pa, _, _, ba = bootstrap(ca, ta, B, seed)
    pb, _, _, bb = bootstrap(cb, tb, B, seed)  # same seed -> same resamples -> paired
    d = (bb - ba)[0]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"diff": float(pb[0] - pa[0]), "lo": float(lo), "hi": float(hi), "n": len(both)}


# ============================================================
# RQ5 threshold
# ============================================================
def rq5_threshold(accs, ns, ref_acc, frac=THRESHOLD_FRACTION, min_n=MIN_BIN_N):
    """Walk down from the largest-area bin; see module docstring for the exact rule."""
    crit = frac * ref_acc
    n_bins = len(accs)
    evaluable = [b for b in range(n_bins) if ns[b] >= min_n and accs[b] is not None]
    if not evaluable:
        return {"threshold": None, "censored": False, "criterion": crit, "evaluable_bins": 0}
    lowest = min(evaluable)
    threshold = None
    for b in range(n_bins - 1, -1, -1):
        if b not in evaluable:
            continue
        if accs[b] >= crit:
            threshold = b / n_bins
        else:
            break
    return {"threshold": threshold,
            "censored": threshold is not None and abs(threshold - lowest / n_bins) < 1e-12,
            "criterion": crit, "evaluable_bins": len(evaluable)}


# ============================================================
# Analysis (rows -> summary + printed tables)
# ============================================================
def fmt_ci(p, lo, hi):
    if p is None or np.isnan(p):
        return "      n/a       "
    return f"{p * 100:5.1f} [{lo * 100:4.1f},{hi * 100:5.1f}]"


def analyze(rows, B=1000, seed=0):
    signs = sorted({r["base_image_id"] for r in rows})
    summary = {"n_images": len(rows), "n_signs": len(signs), "bootstrap": B}

    cnt = Counter(r["category"] for r in rows)
    maj_cls, maj_n = cnt.most_common(1)[0]
    maj_rate = maj_n / len(rows)
    summary["majority"] = {"class": maj_cls, "rate": maj_rate}
    print(f"\nTest images: {len(rows)} | signs: {len(signs)} | majority class "
          f"'{maj_cls}' = {maj_rate * 100:.1f}% (balanced-accuracy chance = 25.0%)")

    # ---------------- overall ----------------
    print("\n" + "=" * 100)
    print(" OVERALL  (accuracy / balanced accuracy, 95% CI from bootstrap over signs)")
    print("=" * 100)
    print(f"{'condition':<17}{'N':>6}  {'accuracy [95% CI]':<22}{'balanced [95% CI]':<22}"
          f"{'majority':>9}{'invalid':>9}")
    summary["overall"] = {}
    ref_acc = {}
    for cond in COND_ORDER:
        sub = [r for r in rows if cond in r["cond"]]
        if not sub:
            continue
        _all_keys, c_all, t_all = build_counts(sub, cond, lambda r: "all", signs)
        p, lo, hi, _ = bootstrap(c_all, t_all, B, seed)
        cat_keys, c_cat, t_cat = build_counts(sub, cond, lambda r: r["category"], signs)
        pc, _, _, ac = bootstrap(c_cat, t_cat, B, seed)
        bp, blo, bhi = balanced(pc, ac)
        sub_maj = Counter(r["category"] for r in sub).most_common(1)[0][1] / len(sub)
        invalid = float(np.mean([r["cond"][cond]["pred"] not in CATEGORIES for r in sub]))
        summary["overall"][cond] = {"n": len(sub), "acc": nz(p[0]), "acc_lo": nz(lo[0]), "acc_hi": nz(hi[0]),
                                    "bal": bp, "bal_lo": blo, "bal_hi": bhi,
                                    "majority_rate": sub_maj, "invalid_rate": invalid}
        print(f"{cond:<17}{len(sub):>6}  {fmt_ci(p[0], lo[0], hi[0]):<22}{fmt_ci(bp, blo, bhi):<22}"
              f"{sub_maj * 100:>8.1f}%{invalid * 100:>8.1f}%")
        if cond == "full":
            for k, v in zip(cat_keys, pc):
                ref_acc[k] = float(v)
            ref_acc["ALL"] = float(p[0])
    print("(foliage_only / occluder_masked use occluded images only, so their majority rate differs)")

    # ---------------- by occlusion level ----------------
    print("\n" + "=" * 100)
    print(" ACCURACY BY OCCLUSION LEVEL (point estimates; CIs are in the JSON)")
    print("=" * 100)
    show = ["full", "gt_crop", "pred_crop", "occluder_masked", "foliage_only"]
    print(f"{'level':<8}" + "".join(f"{c:>17}" for c in show))
    summary["by_level"] = {c: {} for c in show}
    per_level = {}
    for cond in show:
        keys, c, t = build_counts(rows, cond, lambda r: r["occlusion_level"], signs)
        p, lo, hi, _ = bootstrap(c, t, B, seed) if len(keys) else ([], [], [], None)
        for k, pv, lv, hv in zip(keys, p, lo, hi):
            per_level.setdefault(k, {})[cond] = pv
            summary["by_level"][cond][k] = {"acc": nz(pv), "lo": nz(lv), "hi": nz(hv)}
    for lvl in LEVELS:
        label = "0%" if lvl == "0" else lvl + "%"
        print(f"{label:<8}" + "".join(
            f"{(per_level.get(lvl, {}).get(c) * 100):>16.1f}%" if c in per_level.get(lvl, {}) else f"{'-':>17}"
            for c in show))

    # ---------------- RQ4 detail ----------------
    print("\n" + "=" * 100)
    print(" RQ4: classification from the model's OWN predicted visible region")
    print("=" * 100)
    rq4 = {}
    no_box = [r for r in rows if r.get("pred_box") is None]
    rq4["no_usable_box"] = len(no_box)
    purities = [r["purity"] for r in rows if r.get("purity") is not None]
    rq4["mean_purity"] = float(np.mean(purities)) if purities else None
    print(f"images with no usable predicted box (counted as failures): {len(no_box)} of {len(rows)}")
    print(f"mean purity of predicted crops: {rq4['mean_purity'] * 100:.1f}%" if purities else "no purity data")
    hi_p = [r for r in rows if r.get("purity") is not None and r["purity"] >= 0.95 and "pred_crop" in r["cond"]]
    lo_p = [r for r in rows if r.get("purity") is not None and r["purity"] < 0.95 and "pred_crop" in r["cond"]]
    for name, grp in [("purity >= 0.95 (clean evidence)", hi_p), ("purity <  0.95 (some occluder inside)", lo_p)]:
        acc = float(np.mean([r["cond"]["pred_crop"]["correct"] for r in grp])) if grp else None
        rq4[name] = {"n": len(grp), "acc": acc}
        print(f"  {name:<40} n={len(grp):<5} accuracy={'n/a' if acc is None else f'{acc * 100:.1f}%'}")
    rq4["diffs"] = {}
    for a, b in [("gt_crop", "pred_crop"), ("full", "gt_crop"), ("full", "pred_crop")]:
        d = paired_diff(rows, a, b, signs, B, seed)
        rq4["diffs"][f"{b} - {a}"] = d
        if d:
            print(f"  accuracy({b}) - accuracy({a}) = {d['diff'] * 100:+.2f} pts "
                  f"[{d['lo'] * 100:+.2f}, {d['hi'] * 100:+.2f}]  (paired, n={d['n']})")
    summary["rq4"] = rq4

    # ---------------- RQ5 ----------------
    summary["rq5"] = {}
    for cond, area_key in [("gt_crop", "gt_area"), ("pred_crop", "pred_area")]:
        def binned(group_fn):
            keys, c, t = build_counts(
                rows, cond, lambda r: None if bin_of(r.get(area_key)) is None
                else (group_fn(r), bin_of(r.get(area_key))), signs)
            if not keys:
                return {}
            p, lo, hi, _ = bootstrap(c, t, B, seed)
            n = t.sum(axis=1)
            return {k: (nz(p[i]), nz(lo[i]), nz(hi[i]), int(n[i])) for i, k in enumerate(keys)}

        cat_stats, all_stats = binned(lambda r: r["category"]), binned(lambda r: "ALL")
        groups = {}
        for name in CATEGORIES + ["ALL"]:
            src = all_stats if name == "ALL" else cat_stats
            accs, los, his, ns = [], [], [], []
            for b in range(N_BINS):
                a, l, h, n = src.get((name, b), (None, None, None, 0))
                accs.append(a); los.append(l); his.append(h); ns.append(n)
            ref = ref_acc.get(name)
            groups[name] = {"acc": accs, "lo": los, "hi": his, "n": ns, "ref_acc": ref,
                            "threshold": rq5_threshold(accs, ns, ref) if ref is not None else None}
        summary["rq5"][cond] = {"groups": groups}

    gt = summary["rq5"]["gt_crop"]["groups"]
    print("\n" + "=" * 100)
    print(" RQ5: accuracy by crop area (ground-truth crops, RQ3)   cell = accuracy%(n);  '.' = n < "
          f"{MIN_BIN_N}")
    print("=" * 100)
    print(f"{'crop area':<12}" + "".join(f"{n:>15}" for n in ["ALL"] + CATEGORIES))
    for b in range(N_BINS):
        cells = []
        for name in ["ALL"] + CATEGORIES:
            a, n = gt[name]["acc"][b], gt[name]["n"][b]
            cells.append(f"{'.':>9}({n})" if (a is None or n < MIN_BIN_N) else f"{a * 100:>8.1f}%({n})")
        print(f"{b / N_BINS:.1f}-{(b + 1) / N_BINS:.1f}".ljust(12) + "".join(f"{c:>15}" for c in cells))
    for cond in ["gt_crop", "pred_crop"]:
        print(f"\nRecognisability threshold ({cond}; accuracy >= {THRESHOLD_FRACTION:.0%} of full-image accuracy):")
        for name in ["ALL"] + CATEGORIES:
            g = summary["rq5"][cond]["groups"][name]
            t = g["threshold"]
            if t is not None and t["evaluable_bins"] == 0:
                msg = f"not enough data (no bin with n >= {MIN_BIN_N})"
            elif t is None or t["threshold"] is None:
                msg = "no threshold: even the largest evaluated bin falls below the criterion"
            else:
                msg = (f"crop area >= {t['threshold']:.1f}" +
                       ("  (CENSORED: held down to the lowest evaluated bin)" if t["censored"] else ""))
            print(f"  {name:<14} full-image acc={g['ref_acc'] * 100:5.1f}%  criterion={t['criterion'] * 100:5.1f}%  -> {msg}"
                  if t else f"  {name:<14} (no reference accuracy)")

    # ---------------- controls ----------------
    print("\n" + "=" * 100)
    print(" CONTROLS: what does the model answer when there is no sign evidence?")
    print("=" * 100)
    summary["controls"] = {}
    for cond in ["foliage_only", "blank_gray", "blank_black", "blank_white"]:
        sub = [r for r in rows if cond in r["cond"]]
        if not sub:
            continue
        dist = Counter(r["cond"][cond]["pred"] for r in sub).most_common(5)
        summary["controls"][cond] = dist
        acc = summary["overall"][cond]["acc"]
        o = summary["overall"][cond]
        print(f"  {cond:<14} accuracy={acc * 100:5.1f}% (majority {o['majority_rate'] * 100:5.1f}%) | "
              f"balanced={o['bal'] * 100:5.1f}% [{o['bal_lo'] * 100:4.1f},{o['bal_hi'] * 100:5.1f}] vs 25.0% chance"
              f" | answers: {dist}")
    print("  A control is suspicious only if its BALANCED accuracy sits clearly above 25%, i.e. the model separates")
    print("  the classes with no sign evidence. Accuracy below the majority rate just means it answers one constant")
    print("  class, which scores exactly 25% balanced accuracy.")
    return summary


def make_rq5_figure(summary, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centers = (np.arange(N_BINS) + 0.5) / N_BINS * 100
    colors = {"crosswalk": "#1f77b4", "speedlimit": "#2ca02c", "stop": "#d62728", "trafficlight": "#ff7f0e"}

    def series(g, key):
        return np.array([np.nan if (v is None or n < MIN_BIN_N) else v
                         for v, n in zip(g[key], g["n"])], dtype=float)

    gt = summary["rq5"]["gt_crop"]["groups"]
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for cat in CATEGORIES:
        ax.plot(centers, series(gt[cat], "acc") * 100, marker="o", ms=3.5, lw=1.3,
                color=colors[cat], label=cat)
    ax.plot(centers, series(gt["ALL"], "acc") * 100, color="black", lw=2.4, label="all signs (GT crop)")
    ax.fill_between(centers, series(gt["ALL"], "lo") * 100, series(gt["ALL"], "hi") * 100,
                    color="black", alpha=0.12, label="95% CI (bootstrap over signs)")
    pr = summary["rq5"]["pred_crop"]["groups"]["ALL"]
    ax.plot(centers, series(pr, "acc") * 100, color="black", lw=1.4, ls="--", label="all signs (predicted crop)")
    ax.axhline(summary["majority"]["rate"] * 100, color="grey", ls=":", lw=1.2,
               label=f"majority class ({summary['majority']['class']})")
    ax.set_xlabel("area of the crop given to the model (% of the image)")
    ax.set_ylabel("classification accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_xlim(0, 100)
    ax.set_title("Recognisability vs. evidence area (bins with n < %d omitted)" % MIN_BIN_N, fontsize=10)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# ============================================================
# Pipeline (the model call is injected so it can be tested with a fake)
# ============================================================
def run_eval(records, dataset_root, generate_fn, out_dir, B=1000, tag="", make_fig=True):
    os.makedirs(out_dir, exist_ok=True)
    imgs_full, imgs_gt, masks = [], [], []
    for rec in tqdm(records, desc="Loading images"):
        imgs_full.append(Image.open(os.path.join(dataset_root, rec["image_path"])).convert("RGB"))
        imgs_gt.append(Image.open(os.path.join(dataset_root, "visible_crops", rec["image_path"])).convert("RGB"))
        if rec["occlusion_level"] == "0":
            masks.append(None)
        else:
            mp = os.path.join(dataset_root, "occ_masks", rec["occlusion_level"], rec["category"],
                              os.path.basename(rec["image_path"]))
            masks.append(np.array(Image.open(mp).convert("L")) > 0)

    rows = [{"image_path": r["image_path"], "base_image_id": r["base_image_id"], "category": r["category"],
             "occlusion_level": r["occlusion_level"], "gt_area": visible_area_fraction(r),
             "pred_box": None, "pred_area": None, "purity": None, "cond": {}} for r in records]

    # ---- stage 1 (RQ4): the model predicts its own visible box ----
    raw_vis = generate_fn(imgs_full, Q_VISIBLE, 64, "Stage 1: predict visible box")
    imgs_pred = [None] * len(records)
    for i, (rec, raw) in enumerate(zip(records, raw_vis)):
        box = parse_box(raw)
        px = box1000_to_pixels(box, imgs_full[i].width, imgs_full[i].height) if box else None
        if px is None:
            continue
        w, h = imgs_full[i].size
        rows[i]["pred_box"] = box
        rows[i]["pred_area"] = (px[2] - px[0]) * (px[3] - px[1]) / float(w * h)
        rows[i]["purity"] = 1.0 if masks[i] is None else pixel_purity(px, masks[i])
        imgs_pred[i] = imgs_full[i].crop(tuple(px))

    # ---- stage 2: classification under each condition ----
    def classify(cond, indices, images):
        if not indices:
            return
        outs = generate_fn(images, Q_CLASSIFY, 16, f"Classify [{cond}]")
        for i, raw in zip(indices, outs):
            pred = parse_class(raw)
            rows[i]["cond"][cond] = {"pred": pred, "correct": pred == rows[i]["category"]}

    all_idx = list(range(len(records)))
    classify("full", all_idx, imgs_full)
    classify("gt_crop", all_idx, imgs_gt)
    pred_idx = [i for i in all_idx if imgs_pred[i] is not None]
    classify("pred_crop", pred_idx, [imgs_pred[i] for i in pred_idx])
    for i in all_idx:  # no usable box -> failure, not a silent fallback
        if imgs_pred[i] is None:
            rows[i]["cond"]["pred_crop"] = {"pred": None, "correct": False}
    occ_idx = [i for i in all_idx if masks[i] is not None]
    classify("occluder_masked", occ_idx, [occluder_masked(imgs_full[i], masks[i]) for i in occ_idx])
    classify("foliage_only", occ_idx, [foliage_only(imgs_full[i], masks[i]) for i in occ_idx])

    for name, color in BLANKS.items():  # greedy decoding -> one answer applies to every image
        pred = parse_class(generate_fn([Image.new("RGB", (128, 128), color)], Q_CLASSIFY, 16, f"Control [{name}]")[0])
        for r in rows:
            r["cond"][name] = {"pred": pred, "correct": pred == r["category"]}

    summary = analyze(rows, B=B)
    with open(os.path.join(out_dir, f"rq3_rq4_rq5_per_image{tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, f"rq3_rq4_rq5_summary{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if make_fig:
        fig_dir = os.path.join(out_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        path = os.path.join(fig_dir, f"rq5_recognisability{tag}.png")
        make_rq5_figure(summary, path)
        print(f"\nSaved RQ5 figure to {path}")
    print(f"Saved per-image results and summary to {out_dir}")
    return summary, rows


# ============================================================
# Real model (the only model-dependent code)
# ============================================================
def make_generator(adapter_dir, batch_size):
    import torch
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from peft import PeftModel

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "left"  # required for batched generation
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype="auto", device_map="auto")
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    print(f"Loaded adapter {adapter_dir} on {next(model.parameters()).device}")

    def generate(images, question, max_new_tokens, desc=""):
        outs = []
        for start in tqdm(range(0, len(images), batch_size), desc=desc):
            chunk = images[start:start + batch_size]
            texts = []
            for img in chunk:
                messages = [{"role": "user", "content": [{"type": "image", "image": img},
                                                         {"type": "text", "text": question}]}]
                texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            inputs = processor(text=texts, images=chunk, padding=True, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
            outs.extend(processor.batch_decode(trimmed, skip_special_tokens=False,
                                               clean_up_tokenization_spaces=False))
        return outs

    return generate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default=DEFAULT_ADAPTER)
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    ap.add_argument("--tag", default="", help="suffix for output file names (e.g. _seed1)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=None, help="random subset of images (smoke test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(METADATA_PATH) as f:
        records = [r for r in json.load(f) if r["split"] == "test"]
    if args.limit:
        records = random.Random(args.seed).sample(records, min(args.limit, len(records)))
    print(f"Test images: {len(records)}")

    generate_fn = make_generator(args.adapter_dir, args.batch_size)
    run_eval(records, DATASET_ROOT, generate_fn, args.out_dir, B=args.bootstrap, tag=args.tag)


if __name__ == "__main__":
    main()
