"""
extract_region_labels.py

Derives, at near-zero cost, two region-level labels per occluded image
directly from the existing binary occlusion masks:

  1. occluder_bbox: tight bounding box around the occluder (mask==255)
  2. visible_bbox:  the LARGEST axis-aligned rectangle containing ONLY
                     unoccluded pixels (mask==0) -- i.e. the best single
                     contiguous block of visible evidence, computed via
                     the standard "maximal rectangle in a binary matrix"
                     algorithm (histogram + stack method, O(H*W)).

For clean (0% occlusion, "actual/") images, there is no mask file:
occluder_bbox = null, visible_bbox = full image.

Output: region_labels.json, one entry per image, keyed by a relative
image path (relative to the dataset root), e.g.:

  "occluded/40/crosswalk/crosswalk_0000.png": {
      "width": 128, "height": 128,
      "occlusion_level": "40",
      "occluder_bbox": [x1, y1, x2, y2],      // pixel coords, or null
      "occluder_bbox_norm": [x1, y1, x2, y2], // normalised 0-1, or null
      "visible_bbox": [x1, y1, x2, y2],
      "visible_bbox_norm": [x1, y1, x2, y2],
      "visible_area_fraction": 0.60
  }

Usage:
    python extract_region_labels.py
"""

import os
import json
from PIL import Image
import numpy as np

# ============================================================
# CONFIG
# ============================================================
DATASET_ROOT = os.environ.get("MLWA_DATASET_ROOT", "dataset")   # contains actual/, occluded/, occ_masks/
OUTPUT_PATH = os.path.join(DATASET_ROOT, "region_labels.json")
CATEGORIES = ["crosswalk", "speedlimit", "stop", "trafficlight"]
OCCLUSION_LEVELS = [str(x) for x in [10, 20, 30, 40, 50, 60, 70, 80]]


def bbox_from_binary(mask_bool):
    """Tight (x1,y1,x2,y2) bounding box around True pixels, or None if empty."""
    ys, xs = np.where(mask_bool)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def largest_rectangle_in_histogram(heights):
    """Classic O(n) largest-rectangle-in-histogram. Returns (area, left, right, height)."""
    stack = []  # (index, height)
    best = (0, 0, 0, 0)  # area, left, right, height
    heights = heights + [0]  # sentinel
    for i, h in enumerate(heights):
        start = i
        while stack and stack[-1][1] > h:
            idx, height = stack.pop()
            area = height * (i - idx)
            if area > best[0]:
                best = (area, idx, i, height)
            start = idx
        stack.append((start, h))
    return best


def largest_free_rectangle(mask_bool):
    """
    Largest axis-aligned rectangle of all-False (unoccluded) cells in a
    2D boolean array (True = occluded). Returns (x1, y1, x2, y2).
    """
    h, w = mask_bool.shape
    free = ~mask_bool  # True where NOT occluded
    heights = [0] * w
    best_area, best_rect = 0, (0, 0, w, h)  # fallback: full image

    for row in range(h):
        for col in range(w):
            heights[col] = heights[col] + 1 if free[row, col] else 0

        area, left, right, height = largest_rectangle_in_histogram(heights)
        if area > best_area:
            best_area = area
            top = row - height + 1
            best_rect = (left, top, right, row + 1)  # x1, y1, x2, y2

    return list(best_rect)


def normalize(bbox, w, h):
    if bbox is None:
        return None
    x1, y1, x2, y2 = bbox
    return [round(x1 / w, 4), round(y1 / h, 4), round(x2 / w, 4), round(y2 / h, 4)]


def process_image(category, filename, level=None):
    """level=None means the clean/actual image."""
    if level is None:
        rel_image_path = f"actual/{category}/{filename}"
        img_full_path = os.path.join(DATASET_ROOT, "actual", category, filename)
    else:
        rel_image_path = f"occluded/{level}/{category}/{filename}"
        img_full_path = os.path.join(DATASET_ROOT, "occluded", level, category, filename)

    if not os.path.isfile(img_full_path):
        return None

    with Image.open(img_full_path) as im:
        w, h = im.size

    if level is None:
        # Clean image: no occlusion, no mask file.
        occluder_bbox = None
        visible_bbox = [0, 0, w, h]
        visible_area_fraction = 1.0
    else:
        mask_path = os.path.join(DATASET_ROOT, "occ_masks", level, category, filename)
        if not os.path.isfile(mask_path):
            return None
        mask = np.array(Image.open(mask_path).convert("L"))
        occluded_bool = mask > 0

        occluder_bbox = bbox_from_binary(occluded_bool)
        visible_bbox = largest_free_rectangle(occluded_bool)
        visible_area_fraction = round(float((~occluded_bool).mean()), 4)

    return {
        "width": w,
        "height": h,
        "occlusion_level": "0" if level is None else level,
        "occluder_bbox": occluder_bbox,
        "occluder_bbox_norm": normalize(occluder_bbox, w, h),
        "visible_bbox": visible_bbox,
        "visible_bbox_norm": normalize(visible_bbox, w, h),
        "visible_area_fraction": visible_area_fraction,
    }, rel_image_path


def main():
    results = {}
    total, skipped = 0, 0

    # Clean (0%) images
    for cat in CATEGORIES:
        cat_dir = os.path.join(DATASET_ROOT, "actual", cat)
        if not os.path.isdir(cat_dir):
            print(f"!! Missing actual/{cat}, skipping")
            continue
        for fname in sorted(os.listdir(cat_dir)):
            if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                continue
            out = process_image(cat, fname, level=None)
            if out is None:
                skipped += 1
                continue
            data, rel_path = out
            results[rel_path] = data
            total += 1

    # Occluded images, all levels
    for level in OCCLUSION_LEVELS:
        for cat in CATEGORIES:
            cat_dir = os.path.join(DATASET_ROOT, "occluded", level, cat)
            if not os.path.isdir(cat_dir):
                print(f"!! Missing occluded/{level}/{cat}, skipping")
                continue
            for fname in sorted(os.listdir(cat_dir)):
                if not fname.lower().endswith((".png", ".jpg", ".jpeg")):
                    continue
                out = process_image(cat, fname, level=level)
                if out is None:
                    skipped += 1
                    continue
                data, rel_path = out
                results[rel_path] = data
                total += 1

        print(f"Processed occlusion level {level}% ... running total: {total}")

    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=1)

    print(f"\nDone. {total} images processed, {skipped} skipped (missing mask/image).")
    print(f"Saved to {OUTPUT_PATH}")

    # Quick sanity check on a few entries
    print("\nSample entries:")
    for i, (k, v) in enumerate(results.items()):
        if "40/crosswalk/crosswalk_0000" in k or "actual/crosswalk/crosswalk_0000" in k:
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
