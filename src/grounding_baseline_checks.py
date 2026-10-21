"""
grounding_baseline_checks.py

Post-hoc sanity checks on grounding_predictions_test.jsonl. No GPU, no model.

Question 1 -- how much of the model's IoU is real localisation vs. an easy target?
  Compare the model against two trivial predictors that never look at the image:
    * full-image box [0,0,1000,1000]
    * level-prior box: the mean ground-truth box over the TRAIN split at the
      same occlusion level (this baseline is handed the occlusion level, which
      the model is not, so it is a deliberately generous baseline)

Question 2 -- when the visible-region IoU is low, is the predicted box a valid
  but different rectangle, or a much smaller one?
  Report predicted/GT box-area ratio, and for low-IoU (<0.5) predictions the
  median purity and median area ratio.

Usage:
    python grounding_baseline_checks.py
"""

import os
import json
import argparse
import numpy as np
from collections import defaultdict

DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
METADATA_PATH = os.path.join(DATASET_ROOT, "consolidated_metadata.json")
PRED_JSONL = os.path.join(os.environ.get("MLWA_RESULTS_ROOT", "results"), "grounding_predictions_test.jsonl")
OUT_JSON = os.path.join(os.environ.get("MLWA_RESULTS_ROOT", "results"), "grounding_baseline_checks.json")

OCCLUDED_LEVELS = [str(x) for x in range(10, 90, 10)]
FULL_BOX = [0, 0, 1000, 1000]


def to_qwen_scale(norm_bbox):
    x1, y1, x2, y2 = norm_bbox
    return [round(x1 * 1000), round(y1 * 1000), round(x2 * 1000), round(y2 * 1000)]


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def mean_box_by_level(train_records, field):
    """Mean GT box (0-1000 scale) per occlusion level, from the TRAIN split only."""
    acc = defaultdict(list)
    for r in train_records:
        if r[field] is None:
            continue
        acc[r["occlusion_level"]].append(to_qwen_scale(r[field]))
    return {lvl: np.mean(v, axis=0).tolist() for lvl, v in acc.items()}


def baseline_mean_iou(test_records, field, predictor):
    """Mean IoU per occlusion level of a trivial predictor over the TEST split."""
    by_level = defaultdict(list)
    for r in test_records:
        if r[field] is None:
            continue
        pred_box = predictor(r)
        if pred_box is None:  # no prior available for this level -> skip rather than crash
            continue
        by_level[r["occlusion_level"]].append(iou(pred_box, to_qwen_scale(r[field])))
    return {lvl: float(np.mean(v)) for lvl, v in by_level.items()}


def model_mean_iou(preds, task):
    by_level = defaultdict(list)
    for p in preds:
        if p["task"] == task and p["gt_box"] is not None:
            by_level[p["occlusion_level"]].append(p["iou"])
    return {lvl: float(np.mean(v)) for lvl, v in by_level.items()}


def f3(v):
    return "  n/a" if v is None else f"{v:5.3f}"


def analyze(train_records, test_records, preds):
    summary = {}

    # ---------------- Occluder (RQ1) ----------------
    prior_occ = mean_box_by_level(train_records, "occluder_bbox_norm")
    m_occ = model_mean_iou(preds, "localize_occluder")
    full_occ = baseline_mean_iou(test_records, "occluder_bbox_norm", lambda r: FULL_BOX)
    prior_occ_iou = baseline_mean_iou(test_records, "occluder_bbox_norm",
                                      lambda r: prior_occ.get(r["occlusion_level"]))

    print("=" * 70)
    print(" RQ1 occluder box: mean IoU -- model vs trivial baselines")
    print("=" * 70)
    print(f"{'Level':<8}{'Model':>9}{'FullImg':>10}{'LevelPrior':>12}")
    summary["occluder"] = {}
    for lvl in OCCLUDED_LEVELS:
        row = {"model": m_occ.get(lvl), "full_image": full_occ.get(lvl),
               "level_prior": prior_occ_iou.get(lvl)}
        summary["occluder"][lvl] = row
        print(f"{lvl + '%':<8}{f3(row['model']):>9}{f3(row['full_image']):>10}{f3(row['level_prior']):>12}")

    # ---------------- Visible (RQ2) ----------------
    prior_vis = mean_box_by_level(train_records, "visible_bbox_norm")
    m_vis = model_mean_iou(preds, "localize_visible")
    full_vis = baseline_mean_iou(test_records, "visible_bbox_norm", lambda r: FULL_BOX)
    prior_vis_iou = baseline_mean_iou(test_records, "visible_bbox_norm",
                                      lambda r: prior_vis.get(r["occlusion_level"]))

    print("\n" + "=" * 70)
    print(" RQ2 visible box: mean IoU -- model vs trivial baselines")
    print("=" * 70)
    print(f"{'Level':<8}{'Model':>9}{'FullImg':>10}{'LevelPrior':>12}")
    summary["visible"] = {}
    for lvl in ["0"] + OCCLUDED_LEVELS:
        row = {"model": m_vis.get(lvl), "full_image": full_vis.get(lvl),
               "level_prior": prior_vis_iou.get(lvl)}
        summary["visible"][lvl] = row
        label = "0% clean" if lvl == "0" else lvl + "%"
        print(f"{label:<8}{f3(row['model']):>9}{f3(row['full_image']):>10}{f3(row['level_prior']):>12}")

    # ---------------- Area ratio (RQ2) ----------------
    vis_rows = [p for p in preds if p["task"] == "localize_visible" and p["pred_box"] is not None
                and area(p["gt_box"]) > 0]
    print("\n" + "=" * 70)
    print(" RQ2 predicted/GT box-area ratio (1.0 = same size)")
    print("=" * 70)
    print(f"{'Level':<8}{'N':>6}{'mean':>8}{'median':>8}{'<0.5':>8}")
    summary["area_ratio"] = {}
    for lvl in ["0"] + OCCLUDED_LEVELS:
        sub = [p for p in vis_rows if p["occlusion_level"] == lvl]
        if not sub:
            continue
        ratios = np.array([area(p["pred_box"]) / area(p["gt_box"]) for p in sub])
        s = {"n": len(sub), "mean": float(ratios.mean()), "median": float(np.median(ratios)),
             "frac_below_0.5": float((ratios < 0.5).mean())}
        summary["area_ratio"][lvl] = s
        label = "0% clean" if lvl == "0" else lvl + "%"
        print(f"{label:<8}{s['n']:>6}{s['mean']:>8.3f}{s['median']:>8.3f}{s['frac_below_0.5']*100:>7.1f}%")

    low = [p for p in vis_rows if p["iou"] < 0.5]
    summary["low_iou_visible"] = {"count": len(low), "of": len(vis_rows)}
    print(f"\nVisible predictions with IoU < 0.5: {len(low)} of {len(vis_rows)}")
    if low:
        pur = [p["purity"] for p in low if p["purity"] is not None]
        rat = [area(p["pred_box"]) / area(p["gt_box"]) for p in low]
        summary["low_iou_visible"]["median_purity"] = float(np.median(pur)) if pur else None
        summary["low_iou_visible"]["median_area_ratio"] = float(np.median(rat))
        print(f"  median purity     : {np.median(pur):.3f}" if pur else "  median purity     : n/a")
        print(f"  median area ratio : {np.median(rat):.3f}")
        print("  (high purity + ratio near 1  -> valid alternative rectangle;")
        print("   high purity + ratio well below 1 -> valid but much smaller evidence)")

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", default=PRED_JSONL,
                    help="predictions file written by eval_grounding.py (default: grounding-only adapter)")
    ap.add_argument("--tag", default="", help="suffix for the output JSON, e.g. _joint")
    args = ap.parse_args()
    out_json = OUT_JSON.replace(".json", f"{args.tag}.json")

    with open(METADATA_PATH) as f:
        records = json.load(f)
    train_records = [r for r in records if r["split"] == "train"]
    test_records = [r for r in records if r["split"] == "test"]
    preds = []
    with open(args.pred) as f:
        for line in f:
            preds.append(json.loads(line))
    print(f"train records: {len(train_records)}, test records: {len(test_records)}, "
          f"predictions: {len(preds)}\n")

    summary = analyze(train_records, test_records, preds)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved to {out_json}")


if __name__ == "__main__":
    main()
