"""
extract_visible_crops.py

Uses the visible_bbox coordinates from consolidated_metadata.json to
actually crop and save the visible-region patch for every image -- the
real image files needed for RQ3 (classification restricted to
ground-truth visible evidence) and, later, RQ4 (restricted to the
model's own predicted visible region).

Output structure mirrors the original dataset, under a new top-level
folder so nothing overwrites the originals:

  visible_crops/
    actual/<category>/<filename>.png
    occluded/<level>/<category>/<filename>.png

For clean (0% occlusion) images, the "crop" is just the full image
(visible_area_fraction == 1.0), copied through unchanged for
consistency, so every split/level has a matching crop file.

Usage:
    python extract_visible_crops.py
"""

import os
import json
from PIL import Image

DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")
METADATA_PATH = os.path.join(DATASET_ROOT, "consolidated_metadata.json")
CROPS_ROOT = os.path.join(DATASET_ROOT, "visible_crops")


def main():
    with open(METADATA_PATH) as f:
        records = json.load(f)
    print(f"Loaded {len(records)} records from consolidated_metadata.json")

    os.makedirs(CROPS_ROOT, exist_ok=True)

    saved, skipped, errors = 0, 0, 0

    for i, rec in enumerate(records):
        rel_path = rec["image_path"]  # e.g. "occluded/40/crosswalk/crosswalk_0000.png"
        src_path = os.path.join(DATASET_ROOT, rel_path)
        dst_path = os.path.join(CROPS_ROOT, rel_path)

        if os.path.isfile(dst_path):
            skipped += 1
            continue

        if not os.path.isfile(src_path):
            print(f"!! Missing source image: {src_path}")
            errors += 1
            continue

        os.makedirs(os.path.dirname(dst_path), exist_ok=True)

        try:
            with Image.open(src_path) as im:
                im = im.convert("RGB")
                x1, y1, x2, y2 = rec["visible_bbox"]
                # Guard against degenerate (zero-area) boxes
                if x2 <= x1 or y2 <= y1:
                    print(f"!! Degenerate visible_bbox for {rel_path}: {rec['visible_bbox']}, "
                          f"saving full image instead")
                    crop = im
                else:
                    crop = im.crop((x1, y1, x2, y2))
                crop.save(dst_path)
                saved += 1
        except Exception as exc:
            print(f"!! Error processing {rel_path}: {exc}")
            errors += 1

        if (i + 1) % 2000 == 0:
            print(f"  ... {i + 1}/{len(records)} processed")

    print(f"\nDone. Saved: {saved}, already existed (skipped): {skipped}, errors: {errors}")
    print(f"Crops saved under: {CROPS_ROOT}")

    # ---- Quick sanity check on a couple of known examples ----
    print("\nSanity check:")
    for rec in records:
        if rec["image_path"] in (
            "actual/crosswalk/crosswalk_0000.png",
            "occluded/40/crosswalk/crosswalk_0000.png",
        ):
            crop_path = os.path.join(CROPS_ROOT, rec["image_path"])
            if os.path.isfile(crop_path):
                with Image.open(crop_path) as im:
                    print(f"  {rec['image_path']}: expected visible_bbox size "
                          f"{(rec['visible_bbox'][2]-rec['visible_bbox'][0], rec['visible_bbox'][3]-rec['visible_bbox'][1])}, "
                          f"actual saved crop size {im.size}")


if __name__ == "__main__":
    main()
