"""
build_joint_training_data.py

Builds ONE training file for ONE model (Qwen2-VL + a single LoRA adapter) that
covers every task needed for RQ1-RQ5:

  localize_occluder          (existing, from grounding_train.jsonl)  RQ1
  localize_visible           (existing, from grounding_train.jsonl)  RQ2
  classify_full              full image            -> sign category   reference / upper bound
  classify_gt_visible_crop   ground-truth visible-rectangle crop
                             (visible_crops/ folder, occluded levels only) -> sign category   RQ3

The classification question is IDENTICAL for every image condition. Only the
image changes (full / cropped / later: predicted-crop, blank, occluder-only), so
any accuracy difference is attributable to the evidence in the image and not to
the wording of the prompt.

TRAIN split only. Test signs are never used here.

Usage:
    python build_joint_training_data.py
"""

import os
import json
from collections import Counter

DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
METADATA_PATH = os.path.join(DATASET_ROOT, "consolidated_metadata.json")
GROUNDING_JSONL = os.path.join(DATASET_ROOT, "grounding_train.jsonl")
OUTPUT_PATH = os.path.join(DATASET_ROOT, "joint_train.jsonl")

CROP_ROOT = "visible_crops"
Q_CLASSIFY = "What type of road sign is shown?"  # taken from the dataset's own classification questions
CATEGORIES = {"crosswalk", "speedlimit", "stop", "trafficlight"}


def build_examples(train_records, grounding_examples):
    for r in train_records:
        assert r["split"] == "train", "non-train record leaked into the training set"
        assert r["category"] in CATEGORIES, f"unexpected category {r['category']!r}"
    for g in grounding_examples:
        assert g["split"] == "train", "non-train grounding example leaked into the training set"

    examples = list(grounding_examples)

    for rec in train_records:
        base = {
            "base_image_id": rec["base_image_id"],
            "category": rec["category"],
            "occlusion_level": rec["occlusion_level"],
            "split": rec["split"],
        }
        examples.append({**base, "image_path": rec["image_path"], "task": "classify_full",
                         "question": Q_CLASSIFY, "answer": rec["category"]})

        # Clean images: the visible crop IS the full image, so it would be an exact duplicate.
        if rec["occlusion_level"] != "0":
            x1, y1, x2, y2 = rec["visible_bbox"]
            frac = (x2 - x1) * (y2 - y1) / float(rec["width"] * rec["height"])
            examples.append({**base, "image_path": f"{CROP_ROOT}/{rec['image_path']}",
                             "task": "classify_gt_visible_crop", "question": Q_CLASSIFY,
                             "answer": rec["category"], "crop_area_fraction": round(frac, 4)})
    return examples


def main():
    with open(METADATA_PATH) as f:
        records = json.load(f)
    train_records = [r for r in records if r["split"] == "train"]

    grounding = []
    with open(GROUNDING_JSONL) as f:
        for line in f:
            grounding.append(json.loads(line))
    print(f"train records: {len(train_records)} | existing grounding examples: {len(grounding)}")

    examples = build_examples(train_records, grounding)

    missing = [e["image_path"] for e in examples
               if not os.path.isfile(os.path.join(DATASET_ROOT, e["image_path"]))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image files missing, e.g. {missing[:3]}")

    with open(OUTPUT_PATH, "w") as f:
        for e in examples:
            f.write(json.dumps(e) + "\n")

    print(f"\nWrote {len(examples)} examples to {OUTPUT_PATH}")
    print("By task:")
    for task, n in sorted(Counter(e["task"] for e in examples).items()):
        print(f"  {task:<26} {n}")
    print("Classification answers (train):")
    for cat, n in sorted(Counter(e["answer"] for e in examples
                                 if e["task"] == "classify_full").items()):
        print(f"  {cat:<14} {n}")


if __name__ == "__main__":
    main()
