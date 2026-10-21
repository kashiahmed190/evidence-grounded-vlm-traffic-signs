"""
build_grounding_training_data.py

Converts the TRAIN split of consolidated_metadata.json into Qwen2-VL
instruction-tuning examples for two grounding tasks:

  Task A (RQ1) -- localize_occluder:
    "Locate the occluding region in this image. If there is no
    occlusion, say so."
    -> target uses Qwen2-VL's own native grounding format (confirmed
       empirically from the base model's real output):
         <|object_ref_start|>occluded region<|object_ref_end|>
         <|box_start|>(x1,y1),(x2,y2)<|box_end|>
       with coordinates on Qwen2-VL's native 0-1000 integer scale.
    -> for CLEAN (0%) images, there is no occluder: the target is a
       plain sentence stating no occlusion is present (no box).

  Task B (RQ2) -- localize_visible:
    "Locate the largest unoccluded region of the sign in this image."
    -> target uses the same box format, built from visible_bbox_norm.
       Every image (clean or occluded) has a valid visible region.

Output: grounding_train.jsonl, one JSON object per line, e.g.:

  {"image_path": "occluded/40/crosswalk/crosswalk_0000.png",
   "task": "localize_occluder",
   "question": "...",
   "answer": "<|object_ref_start|>occluded region<|object_ref_end|><|box_start|>(180,0),(820,1000)<|box_end|>",
   "base_image_id": "crosswalk_0000", "category": "crosswalk",
   "occlusion_level": "40", "split": "train"}

Usage:
    python build_grounding_training_data.py
"""

import os
import json

DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
METADATA_PATH = os.path.join(DATASET_ROOT, "consolidated_metadata.json")
OUTPUT_PATH = os.path.join(DATASET_ROOT, "grounding_train.jsonl")

Q_OCCLUDER = "Locate the occluding region in this image. If there is no occlusion, say so."
Q_VISIBLE = "Locate the largest unoccluded region of the sign in this image."

NO_OCCLUSION_ANSWER = "There is no occlusion in this image."


def to_qwen_scale(norm_bbox):
    """Convert [x1,y1,x2,y2] on a 0-1 scale to Qwen2-VL's native 0-1000 integer scale."""
    x1, y1, x2, y2 = norm_bbox
    return [round(x1 * 1000), round(y1 * 1000), round(x2 * 1000), round(y2 * 1000)]


def format_box_answer(label, qwen_bbox):
    x1, y1, x2, y2 = qwen_bbox
    return (f"<|object_ref_start|>{label}<|object_ref_end|>"
            f"<|box_start|>({x1},{y1}),({x2},{y2})<|box_end|>")


def main():
    with open(METADATA_PATH) as f:
        records = json.load(f)
    train_records = [r for r in records if r["split"] == "train"]
    print(f"Loaded {len(records)} total records, {len(train_records)} in train split")

    examples = []

    for rec in train_records:
        base_fields = {
            "image_path": rec["image_path"],
            "base_image_id": rec["base_image_id"],
            "category": rec["category"],
            "occlusion_level": rec["occlusion_level"],
            "split": rec["split"],
        }

        # ---- Task A: localize_occluder ----
        if rec["occluder_bbox_norm"] is None:
            occluder_answer = NO_OCCLUSION_ANSWER
        else:
            qwen_box = to_qwen_scale(rec["occluder_bbox_norm"])
            occluder_answer = format_box_answer("occluded region", qwen_box)

        examples.append({
            **base_fields,
            "task": "localize_occluder",
            "question": Q_OCCLUDER,
            "answer": occluder_answer,
        })

        # ---- Task B: localize_visible ----
        qwen_box = to_qwen_scale(rec["visible_bbox_norm"])
        visible_answer = format_box_answer("visible region", qwen_box)

        examples.append({
            **base_fields,
            "task": "localize_visible",
            "question": Q_VISIBLE,
            "answer": visible_answer,
        })

    with open(OUTPUT_PATH, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"\nWrote {len(examples)} training examples "
          f"({len(train_records)} images x 2 tasks each)")
    print(f"Saved to {OUTPUT_PATH}")

    # ---- Sanity check: show a few example lines ----
    print("\nSample examples:")
    shown_clean, shown_occluded = False, False
    for ex in examples:
        if ex["occlusion_level"] == "0" and ex["task"] == "localize_occluder" and not shown_clean:
            print(f"  [clean, occluder task] {json.dumps(ex)}")
            shown_clean = True
        if ex["occlusion_level"] == "40" and ex["base_image_id"] == "crosswalk_0000" and not shown_occluded:
            print(f"  [40%, {ex['task']}] {json.dumps(ex)}")
            if ex["task"] == "localize_visible":
                shown_occluded = True


if __name__ == "__main__":
    main()
