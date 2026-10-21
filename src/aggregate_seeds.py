"""
aggregate_seeds.py

Pools the per-seed result files into mean +/- std over TRAINING seeds, for every headline number.

Two different sources of uncertainty are in play and they are NOT interchangeable:
  * the 95% bootstrap CIs inside each seed's own summary reflect which TEST SIGNS were drawn;
  * the spread across seeds reflects TRAINING randomness (initialisation, data order).
With only a few seeds the std is a rough guide, not a precise estimate.

Reads, per seed (tags are the ones used with --tag when running the evaluations):
  seed 0 : rq3_rq4_rq5_summary.json          grounding_eval_summary_joint.json
  seed 1 : rq3_rq4_rq5_summary_seed1.json    grounding_eval_summary_joint_seed1.json
  seed 2 : rq3_rq4_rq5_summary_seed2.json    grounding_eval_summary_joint_seed2.json
A missing file is reported and that seed is skipped for that table (n is shown for every row).

Usage:
    python aggregate_seeds.py
"""

import os
import json
import argparse

import numpy as np

RESULTS = os.environ.get("MLWA_RESULTS_ROOT", "results")
SEEDS = {0: ("", "_joint"), 1: ("_seed1", "_joint_seed1"), 2: ("_seed2", "_joint_seed2")}
LEVELS = [str(x) for x in range(10, 90, 10)]
CATS = ["crosswalk", "speedlimit", "stop", "trafficlight"]
CONDS = ["full", "gt_crop", "pred_crop", "occluder_masked", "foliage_only"]


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def dig(d, keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def agg(values):
    v = np.array([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None
    return {"n": int(len(v)), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if len(v) > 1 else float("nan"),
            "min": float(v.min()), "max": float(v.max())}


def fmt(v, kind):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if kind == "pct":
        return f"{v * 100:.1f}"
    if kind == "pp":
        return f"{v * 100:+.2f}"
    if kind == "iou":
        return f"{v:.3f}"
    return f"{v:.0f}"


def row(label, kind, values):
    a = agg(values)
    out = {"label": label, "kind": kind, "values": values, "agg": a}
    if a is None:
        txt = f"{label:<40}{'no data':>18}"
    else:
        spread = f"{fmt(a['mean'], kind)} +/- {fmt(a['std'], kind) if kind != 'pp' else fmt(a['std'], 'pct')}"
        per_seed = "  ".join(fmt(v, kind) if v is not None else "-" for v in values)
        txt = (f"{label:<40}{spread:>18}{fmt(a['min'], kind):>9}{fmt(a['max'], kind):>9}"
               f"   n={a['n']}   [{per_seed}]")
    return out, txt


def table(title, rows, units):
    print("\n" + "=" * 112)
    print(f" {title}   ({units}; mean +/- std over seeds, then min, max, and the per-seed values)")
    print("=" * 112)
    results = []
    for label, kind, values in rows:
        r, txt = row(label, kind, values)
        results.append(r)
        print(txt)
    return results


def collect(results_dir):
    rq, gr = {}, {}
    for s, (rq_tag, gr_tag) in SEEDS.items():
        rq[s] = load(os.path.join(results_dir, f"rq3_rq4_rq5_summary{rq_tag}.json"))
        gr[s] = load(os.path.join(results_dir, f"grounding_eval_summary{gr_tag}.json"))
    return rq, gr


def per_seed(src, fn):
    return [fn(src[s]) if src[s] is not None else None for s in SEEDS]


def occluded_only_iou(g, section):
    vals = [dig(g, [section, l, "mean_iou"]) for l in LEVELS]
    return None if any(v is None for v in vals) else float(np.mean(vals))


def threshold_text(t):
    if t is None or t.get("threshold") is None:
        return "no data" if (t or {}).get("evaluable_bins", 1) == 0 else "none"
    return f">={t['threshold']:.1f}" + ("*" if t.get("censored") else "")


def build(rq, gr):
    out = {}
    present = {"rq3_rq4_rq5": [s for s in SEEDS if rq[s] is not None],
               "grounding": [s for s in SEEDS if gr[s] is not None]}
    print(f"seeds with RQ3-RQ5 results: {present['rq3_rq4_rq5']} | with grounding results: {present['grounding']}")
    out["present"] = present

    out["classification_accuracy"] = table(
        "RQ3 / RQ4 classification accuracy, all test images",
        [(c, "pct", per_seed(rq, lambda r, c=c: dig(r, ["overall", c, "acc"]))) for c in CONDS], "%")
    out["classification_balanced"] = table(
        "Balanced accuracy (chance = 25%)",
        [(c, "pct", per_seed(rq, lambda r, c=c: dig(r, ["overall", c, "bal"])))
         for c in CONDS + ["blank_gray"]], "%")
    out["rq4"] = table(
        "RQ4 detail",
        [("accuracy(pred_crop) - accuracy(gt_crop)", "pp", per_seed(rq, lambda r: dig(r, ["rq4", "diffs", "pred_crop - gt_crop", "diff"]))),
         ("accuracy(gt_crop) - accuracy(full)", "pp", per_seed(rq, lambda r: dig(r, ["rq4", "diffs", "gt_crop - full", "diff"]))),
         ("accuracy(pred_crop) - accuracy(full)", "pp", per_seed(rq, lambda r: dig(r, ["rq4", "diffs", "pred_crop - full", "diff"]))),
         ("mean purity of predicted crops", "pct", per_seed(rq, lambda r: dig(r, ["rq4", "mean_purity"]))),
         ("images with no usable box", "int", per_seed(rq, lambda r: dig(r, ["rq4", "no_usable_box"])))],
        "% points for the first three")

    # RQ5 curve: pooled accuracy per crop-area bin
    for cond in ["gt_crop", "pred_crop"]:
        rows = []
        for b in range(10):
            vals = per_seed(rq, lambda r, b=b: (dig(r, ["rq5", cond, "groups", "ALL", "acc"]) or [None] * 10)[b])
            ns = per_seed(rq, lambda r, b=b: (dig(r, ["rq5", cond, "groups", "ALL", "n"]) or [0] * 10)[b])
            n0 = next((n for n in ns if n), 0)
            ok = [v if (n or 0) >= 10 else None for v, n in zip(vals, ns)]
            rows.append((f"area {b / 10:.1f}-{(b + 1) / 10:.1f}  (n~{n0})", "pct", ok))
        out[f"rq5_{cond}"] = table(f"RQ5 pooled accuracy by crop area ({cond}); bins with n < 10 omitted", rows, "%")

    print("\nRQ5 recognisability thresholds per seed (gt_crop; '*' = censored at the lowest evaluated bin):")
    out["rq5_thresholds"] = {}
    for name in ["ALL"] + CATS:
        txts = per_seed(rq, lambda r, name=name: threshold_text(dig(r, ["rq5", "gt_crop", "groups", name, "threshold"])))
        out["rq5_thresholds"][name] = txts
        print(f"  {name:<14}" + "   ".join(f"seed{s}: {t if t else '-':<9}" for s, t in zip(SEEDS, txts)))

    # grounding
    out["rq1"] = table(
        "RQ1 occluder localization (occluded images)",
        [("mean IoU", "iou", per_seed(gr, lambda g: dig(g, ["RQ1_occluder", "all_occluded", "mean_iou"]))),
         ("Acc@0.5", "pct", per_seed(gr, lambda g: dig(g, ["RQ1_occluder", "all_occluded", "acc@0.5"]))),
         ("Acc@0.75", "pct", per_seed(gr, lambda g: dig(g, ["RQ1_occluder", "all_occluded", "acc@0.75"]))),
         ("clean images called 'no occlusion'", "pct", per_seed(gr, lambda g: dig(g, ["RQ1_occluder", "clean_no_occlusion_accuracy", "accuracy"])))],
        "IoU / %")
    out["rq2"] = table(
        "RQ2 visible-region identification",
        [("mean IoU, occluded levels only", "iou", per_seed(gr, lambda g: occluded_only_iou(g, "RQ2_visible"))),
         ("mean IoU, all images (incl. trivial clean)", "iou", per_seed(gr, lambda g: dig(g, ["RQ2_visible", "all", "mean_iou"]))),
         ("Acc@0.5, all images", "pct", per_seed(gr, lambda g: dig(g, ["RQ2_visible", "all", "acc@0.5"]))),
         ("Acc@0.75, all images", "pct", per_seed(gr, lambda g: dig(g, ["RQ2_visible", "all", "acc@0.75"]))),
         ("purity, all images", "pct", per_seed(gr, lambda g: dig(g, ["RQ2_visible", "all", "mean_purity"])))],
        "IoU / %")
    out["rq1_by_level"] = table(
        "RQ1 mean IoU by occlusion level",
        [(f"{l}%", "iou", per_seed(gr, lambda g, l=l: dig(g, ["RQ1_occluder", l, "mean_iou"]))) for l in LEVELS], "IoU")
    out["rq2_by_level"] = table(
        "RQ2 mean IoU by occlusion level",
        [(f"{l}%", "iou", per_seed(gr, lambda g, l=l: dig(g, ["RQ2_visible", l, "mean_iou"]))) for l in LEVELS], "IoU")
    out["rq2_by_category"] = table(
        "RQ2 mean IoU by sign category",
        [(c, "iou", per_seed(gr, lambda g, c=c: dig(g, ["RQ2_visible", "by_category", c, "mean_iou"]))) for c in CATS], "IoU")
    return out


def training_summary(results_dir):
    print("\n" + "=" * 112)
    print(" TRAINING (from train_log.json). Seeds 1 and 2 shared one GPU, so their times are inflated;")
    print(" quote seed 0's time (it ran alone) as the training cost.")
    print("=" * 112)
    out = {}
    for s in SEEDS:
        log = load(os.path.join(results_dir, f"qwen2vl_joint_lora_seed{s}", "train_log.json"))
        if not log:
            print(f"  seed {s}: no train_log.json")
            continue
        hours = sum(e["seconds"] for e in log) / 3600
        out[s] = {"hours": hours, "final_loss": log[-1]["avg_loss"], "epochs": len(log)}
        print(f"  seed {s}: {len(log)} epochs, {hours:.2f} h, final avg loss {log[-1]['avg_loss']:.4f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=RESULTS)
    ap.add_argument("--out", default=None, help="JSON output (default: <results-dir>/seed_aggregate.json)")
    args = ap.parse_args()

    rq, gr = collect(args.results_dir)
    out = build(rq, gr)
    out["training"] = training_summary(args.results_dir)
    path = args.out or os.path.join(args.results_dir, "seed_aggregate.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, default=lambda o: None)
    print(f"\nSaved to {path}")
    print("\nReminder: the std across seeds covers TRAINING randomness only; each seed's own CIs cover test-sign sampling.")


if __name__ == "__main__":
    main()
