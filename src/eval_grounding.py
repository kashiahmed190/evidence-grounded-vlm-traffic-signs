"""
eval_grounding.py

Evaluates the LoRA-fine-tuned Qwen2-VL on the held-out TEST split for:

  RQ1  localize_occluder : IoU between predicted and ground-truth occluder box.
                           Clean (0%) images have no occluder, so the model is
                           scored on correctly saying "no occlusion".
  RQ2  localize_visible  : IoU between predicted and ground-truth "largest
                           unoccluded rectangle", PLUS box purity -- the fraction
                           of the predicted box that is genuinely unoccluded
                           (computed from the real occlusion masks). Purity
                           matters because the ground-truth rectangle is not
                           unique (ties are possible), so a valid alternative
                           rectangle can get a low IoU yet still be perfectly
                           usable evidence for RQ3/RQ4.

Decoding is greedy (do_sample=False) so results are reproducible.

All raw predictions are saved to a JSONL file. The predicted visible boxes in
that file are the input needed later for RQ4 (classification on the model's
OWN predicted visible region).

Usage:
    nohup python -u eval_grounding.py > ../logs/eval_grounding_log.txt 2>&1 &
"""

import os
os.environ["USE_TF"] = "0"

import re
import json
import argparse
import numpy as np
import torch
from collections import defaultdict
from PIL import Image
from tqdm import tqdm

from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from peft import PeftModel

# ============================================================
# CONFIG
# ============================================================
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"
DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
METADATA_PATH = os.path.join(DATASET_ROOT, "consolidated_metadata.json")
ADAPTER_DIR = os.path.join(os.environ.get("MLWA_RESULTS_ROOT", "results"), "qwen2vl_grounding_lora/epoch_3")
OUTPUT_JSONL = os.path.join(os.environ.get("MLWA_RESULTS_ROOT", "results"), "grounding_predictions_test.jsonl")
SUMMARY_JSON = os.path.join(os.environ.get("MLWA_RESULTS_ROOT", "results"), "grounding_eval_summary.json")

BATCH_SIZE = 16
MAX_NEW_TOKENS = 64

# Must match the training questions EXACTLY
Q_OCCLUDER = "Locate the occluding region in this image. If there is no occlusion, say so."
Q_VISIBLE = "Locate the largest unoccluded region of the sign in this image."

BOX_RE = re.compile(r"<\|box_start\|>\((\d+),(\d+)\),\((\d+),(\d+)\)<\|box_end\|>")


# ============================================================
# Pure helper functions
# ============================================================
def parse_box(text):
    """Extract [x1,y1,x2,y2] (0-1000 scale) from Qwen2-VL grounding markup, or None."""
    m = BOX_RE.search(text)
    return [int(g) for g in m.groups()] if m else None


def says_no_occlusion(text):
    return "no occlusion" in text.lower()


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def to_qwen_scale(norm_bbox):
    x1, y1, x2, y2 = norm_bbox
    return [round(x1 * 1000), round(y1 * 1000), round(x2 * 1000), round(y2 * 1000)]


def box_purity(box, mask_arr, w, h):
    """Fraction of the predicted box (0-1000 scale) that is NOT occluded. None if degenerate."""
    x1 = int(round(box[0] / 1000 * w))
    y1 = int(round(box[1] / 1000 * h))
    x2 = int(round(box[2] / 1000 * w))
    y2 = int(round(box[3] / 1000 * h))
    x1, x2 = max(0, min(w, x1)), max(0, min(w, x2))
    y1, y2 = max(0, min(h, y1)), max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    region = mask_arr[y1:y2, x1:x2]
    return float(1.0 - (region > 0).mean())


# ============================================================
# Summaries
# ============================================================
def mean_or_none(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def summarize_localization(rows):
    n = len(rows)
    ious = [r["iou"] for r in rows]
    return {
        "n": n,
        "mean_iou": mean_or_none(ious),
        "acc@0.5": float(np.mean([i >= 0.5 for i in ious])) if n else None,
        "acc@0.75": float(np.mean([i >= 0.75 for i in ious])) if n else None,
        "no_box_rate": float(np.mean([r["pred_box"] is None for r in rows])) if n else None,
        "mean_purity": mean_or_none([r.get("purity") for r in rows]),
    }


def fmt(v, pct=False):
    if v is None:
        return "  n/a"
    return f"{v * 100:5.1f}%" if pct else f"{v:5.3f}"


# ============================================================
# Main
# ============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", default=ADAPTER_DIR,
                    help="LoRA adapter to evaluate (default: the grounding-only epoch_3)")
    ap.add_argument("--tag", default="",
                    help="suffix for the output file names, e.g. _joint, so nothing is overwritten")
    args = ap.parse_args()
    adapter_dir = args.adapter_dir
    output_jsonl = OUTPUT_JSONL.replace(".jsonl", f"{args.tag}.jsonl")
    summary_json = SUMMARY_JSON.replace(".json", f"{args.tag}.json")
    print(f"Adapter: {adapter_dir}")

    with open(METADATA_PATH) as f:
        records = json.load(f)
    test_records = [r for r in records if r["split"] == "test"]
    print(f"Test records: {len(test_records)}")

    jobs = []
    for rec in test_records:
        gt_occ = None if rec["occluder_bbox_norm"] is None else to_qwen_scale(rec["occluder_bbox_norm"])
        gt_vis = to_qwen_scale(rec["visible_bbox_norm"])
        jobs.append({"rec": rec, "task": "localize_occluder", "question": Q_OCCLUDER, "gt_box": gt_occ})
        jobs.append({"rec": rec, "task": "localize_visible", "question": Q_VISIBLE, "gt_box": gt_vis})
    print(f"Total generation jobs: {len(jobs)}")

    print("Loading base model + LoRA adapter...")
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "left"  # required for batched generation
    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype="auto", device_map="auto")
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    print("Model ready on", next(model.parameters()).device)

    results = []
    for start in tqdm(range(0, len(jobs), BATCH_SIZE), desc="Generating"):
        batch_jobs = jobs[start:start + BATCH_SIZE]
        images, texts = [], []
        for job in batch_jobs:
            img = Image.open(os.path.join(DATASET_ROOT, job["rec"]["image_path"])).convert("RGB")
            images.append(img)
            messages = [{"role": "user", "content": [
                {"type": "image", "image": img},
                {"type": "text", "text": job["question"]},
            ]}]
            texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out)]
        decoded = processor.batch_decode(trimmed, skip_special_tokens=False,
                                         clean_up_tokenization_spaces=False)

        for job, raw in zip(batch_jobs, decoded):
            rec = job["rec"]
            pred_box = parse_box(raw)
            pred_none = says_no_occlusion(raw) and pred_box is None
            gt_box = job["gt_box"]

            row = {
                "image_path": rec["image_path"],
                "base_image_id": rec["base_image_id"],
                "category": rec["category"],
                "occlusion_level": rec["occlusion_level"],
                "task": job["task"],
                "raw_output": raw,
                "pred_box": pred_box,
                "pred_says_no_occlusion": pred_none,
                "gt_box": gt_box,
                "iou": None,
                "purity": None,
                "no_occlusion_correct": None,
            }

            if job["task"] == "localize_occluder":
                if gt_box is None:  # clean image: correct answer is "no occlusion"
                    row["no_occlusion_correct"] = bool(pred_none)
                    row["iou"] = 1.0 if pred_none else 0.0
                else:
                    row["iou"] = iou(pred_box, gt_box) if pred_box is not None else 0.0
            else:  # localize_visible
                row["iou"] = iou(pred_box, gt_box) if pred_box is not None else 0.0
                if pred_box is not None:
                    if rec["occlusion_level"] == "0":
                        mask_arr = np.zeros((rec["height"], rec["width"]), dtype=np.uint8)
                    else:
                        mask_path = os.path.join(DATASET_ROOT, "occ_masks", rec["occlusion_level"],
                                                 rec["category"], os.path.basename(rec["image_path"]))
                        mask_arr = np.array(Image.open(mask_path).convert("L"))
                    row["purity"] = box_purity(pred_box, mask_arr, rec["width"], rec["height"])

            results.append(row)

    with open(output_jsonl, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved {len(results)} predictions to {output_jsonl}")

    # ---------------- Summaries ----------------
    levels = [str(x) for x in [10, 20, 30, 40, 50, 60, 70, 80]]
    summary = {"RQ1_occluder": {}, "RQ2_visible": {}}

    occ_rows = [r for r in results if r["task"] == "localize_occluder"]
    clean_rows = [r for r in occ_rows if r["occlusion_level"] == "0"]
    occluded_rows = [r for r in occ_rows if r["occlusion_level"] != "0"]

    print("\n" + "=" * 78)
    print(" RQ1 -- OCCLUDER LOCALIZATION (occluded images, levels 10-80%)")
    print("=" * 78)
    print(f"{'Level':<8}{'N':>6}{'meanIoU':>10}{'Acc@.5':>10}{'Acc@.75':>10}{'NoBox':>10}")
    for lvl in levels:
        s = summarize_localization([r for r in occluded_rows if r["occlusion_level"] == lvl])
        summary["RQ1_occluder"][lvl] = s
        print(f"{lvl + '%':<8}{s['n']:>6}{fmt(s['mean_iou']):>10}{fmt(s['acc@0.5'], True):>10}"
              f"{fmt(s['acc@0.75'], True):>10}{fmt(s['no_box_rate'], True):>10}")
    s_all = summarize_localization(occluded_rows)
    summary["RQ1_occluder"]["all_occluded"] = s_all
    print(f"{'ALL':<8}{s_all['n']:>6}{fmt(s_all['mean_iou']):>10}{fmt(s_all['acc@0.5'], True):>10}"
          f"{fmt(s_all['acc@0.75'], True):>10}{fmt(s_all['no_box_rate'], True):>10}")

    clean_correct = [r["no_occlusion_correct"] for r in clean_rows]
    clean_acc = float(np.mean(clean_correct)) if clean_correct else None
    summary["RQ1_occluder"]["clean_no_occlusion_accuracy"] = {"n": len(clean_rows), "accuracy": clean_acc}
    print(f"\nClean (0%) images correctly identified as 'no occlusion': "
          f"{fmt(clean_acc, True)} (N={len(clean_rows)})")

    vis_rows = [r for r in results if r["task"] == "localize_visible"]
    print("\n" + "=" * 78)
    print(" RQ2 -- VISIBLE-REGION IDENTIFICATION (all levels)")
    print("=" * 78)
    print(f"{'Level':<8}{'N':>6}{'meanIoU':>10}{'Acc@.5':>10}{'Acc@.75':>10}{'NoBox':>10}{'Purity':>10}")
    for lvl in ["0"] + levels:
        s = summarize_localization([r for r in vis_rows if r["occlusion_level"] == lvl])
        summary["RQ2_visible"][lvl] = s
        label = "0% clean" if lvl == "0" else lvl + "%"
        print(f"{label:<8}{s['n']:>6}{fmt(s['mean_iou']):>10}{fmt(s['acc@0.5'], True):>10}"
              f"{fmt(s['acc@0.75'], True):>10}{fmt(s['no_box_rate'], True):>10}{fmt(s['mean_purity'], True):>10}")
    s_all = summarize_localization(vis_rows)
    summary["RQ2_visible"]["all"] = s_all
    print(f"{'ALL':<8}{s_all['n']:>6}{fmt(s_all['mean_iou']):>10}{fmt(s_all['acc@0.5'], True):>10}"
          f"{fmt(s_all['acc@0.75'], True):>10}{fmt(s_all['no_box_rate'], True):>10}{fmt(s_all['mean_purity'], True):>10}")

    print("\nRQ2 by sign category (all levels):")
    summary["RQ2_visible"]["by_category"] = {}
    for cat in ["crosswalk", "speedlimit", "stop", "trafficlight"]:
        s = summarize_localization([r for r in vis_rows if r["category"] == cat])
        summary["RQ2_visible"]["by_category"][cat] = s
        print(f"  {cat:<14} N={s['n']:<5} meanIoU={fmt(s['mean_iou'])}  "
              f"Acc@.5={fmt(s['acc@0.5'], True)}  Purity={fmt(s['mean_purity'], True)}")

    with open(summary_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to {summary_json}")

    print("\nSample raw outputs:")
    for r in results[:6]:
        print(f"  [{r['task']} | {r['image_path']}] {r['raw_output']!r}  gt={r['gt_box']}")


if __name__ == "__main__":
    main()
