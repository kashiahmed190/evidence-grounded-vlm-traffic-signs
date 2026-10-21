"""
colour_baseline_rq5.py

Does COLOUR ALONE explain the VLM's high accuracy on small crops?

Two classifiers that use only colour (no shape, no layout), trained on the SAME data the
VLM saw for classification (every training full image + the ground-truth visible crop of
every occluded training image) and tested on the SAME held-out test images:

  meanrgb  nearest-centroid on the mean RGB colour          (3 numbers per image)
  histknn  5-nearest-neighbours on an 8x8x8 colour histogram (Hellinger features)
           A global histogram throws away WHERE the pixels are, so it has no shape information.
  histknnbal  the same kNN with class-balanced voting (each vote weighted by 1 / class frequency), so the
              63% speed-limit majority in training cannot dominate the vote
  histcent    nearest-centroid on the same histogram features (also unaffected by class frequency)

Each is evaluated on the test full images and on the test ground-truth crops, and compared
with the VLM's per-image results (rq3_rq4_rq5_per_image.jsonl) with the SAME crop-area
bins and the SAME bootstrap over signs, including a paired VLM-minus-baseline difference
per bin.

How to read it: if the VLM clearly beats the baseline in the SMALL-area bins (the 95% CI of
VLM-minus-baseline sits above 0), it recognises something colour alone cannot. If the CI
includes 0 or is negative, colour alone is enough to explain the small-crop accuracy and the
flat RQ5 curve says little about shape recognition.

Usage (needs eval_rq3_rq4_rq5.py in the same folder; no GPU needed):
    python colour_baseline_rq5.py
"""

import os
import json
import argparse

import numpy as np
from PIL import Image
from tqdm import tqdm

import eval_rq3_rq4_rq5 as ev

DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
METADATA_PATH = os.path.join(DATASET_ROOT, "consolidated_metadata.json")
VLM_JSONL = os.path.join(os.environ.get("MLWA_RESULTS_ROOT", "results"), "rq3_rq4_rq5_per_image.jsonl")
OUT_DIR = os.environ.get("MLWA_RESULTS_ROOT", "results")

CATS = ev.CATEGORIES
HIST_BINS = 8
K = 5
NAMES = {"gt_crop": "VLM", "histknn_gt_crop": "hist-kNN", "histknnbal_gt_crop": "kNN-bal",
         "histcent_gt_crop": "hist-cent", "meanrgb_gt_crop": "mean-RGB",
         "full": "VLM", "histknn_full": "hist-kNN", "histknnbal_full": "kNN-bal",
         "histcent_full": "hist-cent", "meanrgb_full": "mean-RGB"}


# ============================================================
# Colour features (no spatial information)
# ============================================================
def mean_rgb(arr):
    return arr.reshape(-1, 3).mean(axis=0) / 255.0


def hellinger_hist(arr, bins=HIST_BINS):
    q = (arr.astype(np.int32) * bins) // 256
    idx = q[..., 0] * bins * bins + q[..., 1] * bins + q[..., 2]
    h = np.bincount(idx.ravel(), minlength=bins ** 3).astype(np.float64)
    h /= h.sum()
    return np.sqrt(h)


# ============================================================
# Classifiers
# ============================================================
def fit_centroids(X, y):
    y = np.asarray(y)
    return {c: X[y == c].mean(axis=0) for c in CATS if (y == c).any()}


def predict_centroid(cents, X):
    names = list(cents)
    M = np.stack([cents[n] for n in names])
    d = ((X[:, None, :] - M[None, :, :]) ** 2).sum(axis=2)
    return [names[i] for i in d.argmin(axis=1)]


def predict_knn(Xtr, ytr, Xte, k=K, chunk=512, balanced=False):
    cls_idx = np.array([CATS.index(c) for c in ytr])
    counts = np.bincount(cls_idx, minlength=len(CATS)).astype(np.float64)
    weights = (1.0 / np.maximum(counts, 1.0)) if balanced else np.ones(len(CATS))
    k = min(k, len(Xtr))
    tr_sq = (Xtr ** 2).sum(axis=1)
    preds = []
    for s in range(0, len(Xte), chunk):
        T = Xte[s:s + chunk]
        d2 = (T ** 2).sum(axis=1)[:, None] + tr_sq[None, :] - 2.0 * (T @ Xtr.T)
        nn = np.argpartition(d2, k - 1, axis=1)[:, :k]
        for row, neigh in enumerate(nn):
            order = neigh[np.argsort(d2[row, neigh])]
            votes = np.bincount(cls_idx[order], weights=weights[cls_idx[order]], minlength=len(CATS))
            tied = set(np.where(np.isclose(votes, votes.max()))[0])
            for j in order:  # tie-break: the nearest neighbour among the tied classes
                if cls_idx[j] in tied:
                    preds.append(CATS[cls_idx[j]])
                    break
    return preds


# ============================================================
# Paired VLM-minus-baseline difference per group (same signs resampled for both)
# ============================================================
def paired_diff_groups(rows, cond_a, cond_b, key_fn, signs, B, seed):
    both = [r for r in rows if cond_a in r["cond"] and cond_b in r["cond"]]
    ka, ca, ta = ev.build_counts(both, cond_a, key_fn, signs)
    kb, cb, tb = ev.build_counts(both, cond_b, key_fn, signs)
    assert ka == kb, "group keys differ between the two conditions"
    pa, _, _, boot_a = ev.bootstrap(ca, ta, B, seed)
    pb, _, _, boot_b = ev.bootstrap(cb, tb, B, seed)  # same seed -> same resampled signs
    lo, hi = np.nanpercentile(boot_a - boot_b, [2.5, 97.5], axis=1)
    n = ta.sum(axis=1)
    return {k: {"diff": ev.nz(pa[i] - pb[i]), "lo": ev.nz(lo[i]), "hi": ev.nz(hi[i]), "n": int(n[i])}
            for i, k in enumerate(ka)}


# ============================================================
# Pipeline
# ============================================================
def load_rgb(dataset_root, rel):
    return np.array(Image.open(os.path.join(dataset_root, rel)).convert("RGB"))


def add_baseline_predictions(train_records, test_records, vlm_rows, dataset_root):
    for r in train_records:
        assert r["split"] == "train", "non-train record in the training set"
    for r in test_records:
        assert r["split"] == "test", "non-test record in the evaluation set"

    Xm, Xh, y = [], [], []
    for rec in tqdm(train_records, desc="Train features"):
        rels = [rec["image_path"]]
        if rec["occlusion_level"] != "0":  # a clean crop would duplicate the full image
            rels.append("visible_crops/" + rec["image_path"])
        for rel in rels:
            a = load_rgb(dataset_root, rel)
            Xm.append(mean_rgb(a)); Xh.append(hellinger_hist(a)); y.append(rec["category"])
    Xm, Xh = np.array(Xm), np.array(Xh)
    cents = fit_centroids(Xm, y)
    cents_h = fit_centroids(Xh, y)
    print(f"Training samples: {len(y)}")

    by_path = {r["image_path"]: r for r in vlm_rows}
    for cond, prefix in [("full", ""), ("gt_crop", "visible_crops/")]:
        Tm, Th, keep = [], [], []
        for rec in tqdm(test_records, desc=f"Test features [{cond}]"):
            if rec["image_path"] not in by_path:
                continue
            a = load_rgb(dataset_root, prefix + rec["image_path"])
            Tm.append(mean_rgb(a)); Th.append(hellinger_hist(a)); keep.append(rec["image_path"])
        pred_m = predict_centroid(cents, np.array(Tm))
        pred_h = predict_knn(Xh, y, np.array(Th))
        pred_hb = predict_knn(Xh, y, np.array(Th), balanced=True)
        pred_hc = predict_centroid(cents_h, np.array(Th))
        for path, pm, ph, phb, phc in zip(keep, pred_m, pred_h, pred_hb, pred_hc):
            row = by_path[path]
            for name, pr in [("meanrgb", pm), ("histknn", ph), ("histknnbal", phb), ("histcent", phc)]:
                row["cond"][f"{name}_{cond}"] = {"pred": pr, "correct": pr == row["category"]}
    return vlm_rows


def analyze(rows, B=1000, seed=0):
    signs = sorted({r["base_image_id"] for r in rows})
    summary = {"n_images": len(rows), "n_signs": len(signs)}
    maj = max(set(r["category"] for r in rows), key=[r["category"] for r in rows].count)
    maj_rate = sum(r["category"] == maj for r in rows) / len(rows)
    summary["majority"] = {"class": maj, "rate": maj_rate}

    print("\n" + "=" * 96)
    print(f" OVERALL on the same {len(rows)} test images (majority class '{maj}' = {maj_rate * 100:.1f}%)")
    print("=" * 96)
    print(f"{'condition':<24}{'accuracy [95% CI]':<24}{'balanced [95% CI]':<24}")
    summary["overall"] = {}
    for cond in ["full", "histknn_full", "histknnbal_full", "histcent_full", "meanrgb_full",
                 "gt_crop", "histknn_gt_crop", "histknnbal_gt_crop", "histcent_gt_crop", "meanrgb_gt_crop"]:
        if not any(cond in r["cond"] for r in rows):
            continue
        _k, c, t = ev.build_counts(rows, cond, lambda r: "all", signs)
        p, lo, hi, _ = ev.bootstrap(c, t, B, seed)
        _kc, cc, tc = ev.build_counts(rows, cond, lambda r: r["category"], signs)
        pc, _, _, ac = ev.bootstrap(cc, tc, B, seed)
        bp, blo, bhi = ev.balanced(pc, ac)
        summary["overall"][cond] = {"acc": ev.nz(p[0]), "lo": ev.nz(lo[0]), "hi": ev.nz(hi[0]),
                                    "bal": bp, "bal_lo": blo, "bal_hi": bhi}
        label = f"{NAMES[cond]} {'full image' if cond.endswith('full') else 'GT crop'}"
        print(f"{label:<24}{ev.fmt_ci(p[0], lo[0], hi[0]):<24}{ev.fmt_ci(bp, blo, bhi):<24}")

    # ---------- per-class recall on GT crops ----------
    print("\nPer-class recall on ground-truth crops:")
    recall_cols = ["gt_crop", "histknn_gt_crop", "histknnbal_gt_crop", "histcent_gt_crop", "meanrgb_gt_crop"]
    print(f"{'class':<14}" + "".join(f"{NAMES[c]:>12}" for c in recall_cols))
    summary["recall_gt_crop"] = {}
    for cat in CATS:
        vals = []
        for cond in recall_cols:
            sub = [r["cond"][cond]["correct"] for r in rows if r["category"] == cat and cond in r["cond"]]
            vals.append(float(np.mean(sub)) if sub else None)
        summary["recall_gt_crop"][cat] = vals
        print(f"{cat:<14}" + "".join(f"{(v * 100 if v is not None else float('nan')):>11.1f}%" for v in vals))

    # ---------- RQ5-style accuracy by crop area ----------
    def bin_key(r):
        return ev.bin_of(r.get("gt_area"))

    cols = ["gt_crop", "histknn_gt_crop", "histknnbal_gt_crop", "meanrgb_gt_crop"]
    stats = {}
    for cond in cols:
        keys, c, t = ev.build_counts(rows, cond, bin_key, signs)
        p, lo, hi, _ = ev.bootstrap(c, t, B, seed)
        n = t.sum(axis=1)
        stats[cond] = {k: (ev.nz(p[i]), ev.nz(lo[i]), ev.nz(hi[i]), int(n[i])) for i, k in enumerate(keys)}
    diff = paired_diff_groups(rows, "gt_crop", "histknn_gt_crop", bin_key, signs, B, seed)
    diff_bal = paired_diff_groups(rows, "gt_crop", "histknnbal_gt_crop", bin_key, signs, B, seed)

    print("\n" + "=" * 96)
    print(f" ACCURACY BY CROP AREA, all signs pooled   ('.' = n < {ev.MIN_BIN_N})")
    print("=" * 96)
    print(f"{'crop area':<11}{'n':>6}{'VLM':>10}{'hist-kNN':>10}{'kNN-bal':>10}{'mean-RGB':>10}"
          f"   {'VLM - hist-kNN [95% CI]':<26}   VLM - kNN-bal [95% CI]")
    summary["by_area"] = []
    for b in range(ev.N_BINS):
        v = [stats[c].get(b) for c in cols]
        n = v[0][3] if v[0] else 0
        d, d2 = diff.get(b), diff_bal.get(b)
        ok = n >= ev.MIN_BIN_N and v[0][0] is not None
        cells = [f"{x[0] * 100:>9.1f}%" if (ok and x and x[0] is not None) else f"{'.':>10}" for x in v]

        def dtxt_of(dd):
            return (f"{dd['diff'] * 100:+6.1f} [{dd['lo'] * 100:+6.1f},{dd['hi'] * 100:+6.1f}]"
                    if ok and dd and dd["diff"] is not None else "      .")

        print(f"{b / ev.N_BINS:.1f}-{(b + 1) / ev.N_BINS:.1f}".ljust(11) + f"{n:>6}" + "".join(cells)
              + "   " + f"{dtxt_of(d):<26}" + "   " + dtxt_of(d2))
        summary["by_area"].append({"bin": b, "n": n,
                                   **{c: (stats[c].get(b) or (None,) * 4)[:3] for c in cols},
                                   "vlm_minus_histknn": d, "vlm_minus_histknnbal": d2})
    print("\nA small-area bin where VLM - kNN (either version) has a 95% CI clearly above 0 means the VLM")
    print("recognises something colour alone cannot. A CI that includes 0 (or is negative) means colour")
    print("alone explains the VLM's accuracy there.")
    summary["_stats"] = {c: {str(k): list(v) for k, v in stats[c].items()} for c in cols}
    return summary


def make_figure(summary, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    centers = (np.arange(ev.N_BINS) + 0.5) / ev.N_BINS * 100
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    spec = [("gt_crop", "VLM (Qwen2-VL + LoRA)", "black", "-", 2.4),
            ("histknn_gt_crop", "colour histogram + kNN", "#d62728", "--", 1.8),
            ("histknnbal_gt_crop", "colour histogram + kNN (class-balanced)", "#9467bd", "-.", 1.8),
            ("meanrgb_gt_crop", "mean RGB + centroid", "#1f77b4", ":", 1.8)]
    for cond, label, color, ls, lw in spec:
        st = summary["_stats"][cond]
        acc, lo, hi = [], [], []
        for b in range(ev.N_BINS):
            v = st.get(str(b))
            ok = v is not None and v[3] >= ev.MIN_BIN_N and v[0] is not None
            acc.append(v[0] * 100 if ok else np.nan)
            lo.append(v[1] * 100 if ok else np.nan)
            hi.append(v[2] * 100 if ok else np.nan)
        ax.plot(centers, acc, color=color, ls=ls, lw=lw, marker="o", ms=3, label=label)
        if cond != "meanrgb_gt_crop":
            ax.fill_between(centers, lo, hi, color=color, alpha=0.10)
    ax.axhline(summary["majority"]["rate"] * 100, color="grey", ls=":", lw=1.2,
               label=f"majority class ({summary['majority']['class']})")
    ax.set_xlabel("area of the crop (% of the image)")
    ax.set_ylabel("classification accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_xlim(0, 100)
    ax.set_title("VLM vs colour-only baselines on ground-truth crops (bins with n < %d omitted)" % ev.MIN_BIN_N,
                 fontsize=9)
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(train_records, test_records, vlm_rows, dataset_root, out_dir, B=1000, make_fig=True):
    os.makedirs(out_dir, exist_ok=True)
    rows = add_baseline_predictions(train_records, test_records, vlm_rows, dataset_root)
    summary = analyze(rows, B=B)
    with open(os.path.join(out_dir, "colour_baseline_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    if make_fig:
        fig_dir = os.path.join(out_dir, "figures")
        os.makedirs(fig_dir, exist_ok=True)
        make_figure(summary, os.path.join(fig_dir, "rq5_vlm_vs_colour_baseline.png"))
        print(f"\nSaved figure to {os.path.join(fig_dir, 'rq5_vlm_vs_colour_baseline.png')}")
    print(f"Saved summary to {out_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vlm-jsonl", default=VLM_JSONL)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()

    with open(METADATA_PATH) as f:
        records = json.load(f)
    train = [r for r in records if r["split"] == "train"]
    test = [r for r in records if r["split"] == "test"]
    with open(args.vlm_jsonl) as f:
        vlm_rows = [json.loads(line) for line in f]
    print(f"train records: {len(train)} | test records: {len(test)} | VLM rows: {len(vlm_rows)}")
    run(train, test, vlm_rows, DATASET_ROOT, args.out_dir, B=args.bootstrap)


if __name__ == "__main__":
    main()
