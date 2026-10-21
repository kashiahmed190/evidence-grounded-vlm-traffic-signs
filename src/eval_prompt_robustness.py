"""
eval_prompt_robustness.py

Is the classification ability tied to the ONE question the model was trained on?

The joint adapter saw exactly one classification question in training:
    "What type of road sign is shown?"
This script asks the same model, on the same test images, eight DIFFERENT phrasings it has
never seen (4 taken from the dataset's own classification questions, 4 from the Gemma
paraphrase table), for two image conditions (full image, ground-truth visible crop).

METRICS (fixed before any result was seen)
  strict   exact category string required (the format the model was trained to produce).
           PRIMARY metric. An answer that is not one of the four class names counts as wrong
           and as 'invalid'.
  lenient  SECONDARY: free text is mapped to a class by keyword (crosswalk / speed limit /
           stop / traffic light); an answer naming zero or several classes is wrong.
           It separates "gave the wrong answer" from "answered correctly in other words".
  Uncertainty: 95% bootstrap over SIGNS (not images). Each prompt is compared with the
  trained prompt by a PAIRED difference (same resampled signs).

Usage:
    python eval_prompt_robustness.py --limit 60          # smoke test
    nohup python -u eval_prompt_robustness.py > ../logs/eval_prompt_robustness.txt 2>&1 &
"""

import os
os.environ["USE_TF"] = "0"

import re
import json
import random
import argparse
from collections import Counter

import numpy as np
from PIL import Image
from tqdm import tqdm

import eval_rq3_rq4_rq5 as ev

DATASET_ROOT = ev.DATASET_ROOT
METADATA_PATH = ev.METADATA_PATH
DEFAULT_ADAPTER = ev.DEFAULT_ADAPTER
DEFAULT_OUT_DIR = ev.DEFAULT_OUT_DIR

PROMPTS = {
    "trained": "What type of road sign is shown?",                 # the ONLY one seen in training
    "ds_1": "Provide the sign category.",                          # dataset's own phrasings
    "ds_2": "Do you know what sign this is?",
    "ds_3": "Identify the traffic sign.",
    "ds_4": "Classify the sign in the image.Can you identify this road sign?",  # as written in the dataset
    "gem_1": "Which type of road sign can be identified here?",     # Gemma paraphrases (Table III)
    "gem_2": "What is the classification of the sign shown?",
    "gem_3": "Can you identify the traffic sign category in the photo?",
    "gem_4": "What category of traffic sign is visible in this image?",
}
CONDS = ["full", "gt_crop"]
MAX_NEW_TOKENS = 24


def lenient_class(raw):
    """Map free text to ONE class by keyword; None if it names no class or several."""
    t = raw.split("<|im_end|>")[0].replace("<|endoftext|>", "").lower()
    letters = re.sub(r"[^a-z ]", " ", t)
    squashed = letters.replace(" ", "")
    hits = []
    if "crosswalk" in squashed or "pedestrian" in letters:
        hits.append("crosswalk")
    if "speedlimit" in squashed or re.search(r"\bspeed\b", letters):
        hits.append("speedlimit")
    if re.search(r"\bstop\b", letters):
        hits.append("stop")
    if "trafficlight" in squashed or "trafficsignal" in squashed:
        hits.append("trafficlight")
    return hits[0] if len(hits) == 1 else None


def run_prompts(records, dataset_root, generate_fn):
    imgs = {"full": [], "gt_crop": []}
    for rec in tqdm(records, desc="Loading images"):
        imgs["full"].append(Image.open(os.path.join(dataset_root, rec["image_path"])).convert("RGB"))
        imgs["gt_crop"].append(Image.open(os.path.join(dataset_root, "visible_crops",
                                                       rec["image_path"])).convert("RGB"))
    rows = [{"image_path": r["image_path"], "base_image_id": r["base_image_id"], "category": r["category"],
             "occlusion_level": r["occlusion_level"], "cond": {}} for r in records]
    for pid, question in PROMPTS.items():
        for cond in CONDS:
            outs = generate_fn(imgs[cond], question, MAX_NEW_TOKENS, f"{cond} | {pid}")
            for row, raw in zip(rows, outs):
                strict = ev.parse_class(raw)
                lenient = lenient_class(raw)
                row["cond"][f"{cond}|{pid}"] = {
                    "pred": strict, "correct": strict == row["category"],
                    "lenient": lenient, "lenient_correct": lenient == row["category"],
                    "raw": raw.split("<|im_end|>")[0][:60]}
    return rows


def analyze(rows, B=1000, seed=0):
    signs = sorted({r["base_image_id"] for r in rows})
    summary = {"n_images": len(rows), "n_signs": len(signs), "prompts": PROMPTS, "results": {}}
    unseen = [p for p in PROMPTS if p != "trained"]
    print(f"\nTest images: {len(rows)} | signs: {len(signs)} | prompts: 1 trained + {len(unseen)} unseen")

    for cond in CONDS:
        print("\n" + "=" * 118)
        print(f" CLASSIFICATION WITH UNSEEN PROMPTS -- condition: {cond}   (strict = exact class name required)")
        print("=" * 118)
        print(f"{'id':<9}{'prompt':<40}{'strict acc [95% CI]':<22}{'balanced':<10}{'invalid':>8}{'lenient':>9}"
              f"   {'vs trained [95% CI]':<22}")
        summary["results"][cond] = {}
        for pid, text in PROMPTS.items():
            key = f"{cond}|{pid}"
            _k, c, t = ev.build_counts(rows, key, lambda r: "all", signs)
            p, lo, hi, _ = ev.bootstrap(c, t, B, seed)
            _kc, cc, tc = ev.build_counts(rows, key, lambda r: r["category"], signs)
            pc, _, _, ac = ev.bootstrap(cc, tc, B, seed)
            bal = float(np.nanmean(pc))
            invalid = float(np.mean([r["cond"][key]["pred"] not in ev.CATEGORIES for r in rows]))
            lenient = float(np.mean([r["cond"][key]["lenient_correct"] for r in rows]))
            d = None if pid == "trained" else ev.paired_diff(rows, f"{cond}|trained", key, signs, B, seed)
            dtxt = "(reference)" if pid == "trained" else (
                f"{d['diff'] * 100:+6.1f} [{d['lo'] * 100:+6.1f},{d['hi'] * 100:+6.1f}]")
            tops = Counter(r["cond"][key]["raw"] for r in rows).most_common(3)
            summary["results"][cond][pid] = {"acc": ev.nz(p[0]), "lo": ev.nz(lo[0]), "hi": ev.nz(hi[0]),
                                             "balanced": bal, "invalid": invalid, "lenient": lenient,
                                             "vs_trained": d, "top_answers": tops}
            print(f"{pid:<9}{text[:38]:<40}{ev.fmt_ci(p[0], lo[0], hi[0]):<22}{bal * 100:>8.1f}%{invalid * 100:>7.1f}%"
                  f"{lenient * 100:>8.1f}%   {dtxt}")
        accs = [summary["results"][cond][p]["acc"] for p in unseen]
        lens = [summary["results"][cond][p]["lenient"] for p in unseen]
        summary["results"][cond]["_unseen"] = {"mean_strict": float(np.mean(accs)), "min_strict": float(np.min(accs)),
                                               "mean_lenient": float(np.mean(lens)), "min_lenient": float(np.min(lens))}
        u = summary["results"][cond]["_unseen"]
        print(f"\nUnseen prompts, {cond}: strict mean {u['mean_strict'] * 100:.1f}% (min {u['min_strict'] * 100:.1f}%) | "
              f"lenient mean {u['mean_lenient'] * 100:.1f}% (min {u['min_lenient'] * 100:.1f}%)")
        bad = [p for p in unseen if summary["results"][cond][p]["invalid"] > 0.05]
        for p in bad:
            print(f"  {p}: {summary['results'][cond][p]['invalid'] * 100:.0f}% invalid; most common answers: "
                  f"{summary['results'][cond][p]['top_answers']}")
    print("\nstrict < lenient means the model answered in other words rather than wrongly.")
    print("A large strict drop with the lenient score intact is a FORMAT effect, not a recognition failure.")
    return summary


def run(records, dataset_root, generate_fn, out_dir, B=1000, tag=""):
    os.makedirs(out_dir, exist_ok=True)
    rows = run_prompts(records, dataset_root, generate_fn)
    summary = analyze(rows, B=B)
    with open(os.path.join(out_dir, f"prompt_robustness_per_image{tag}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, f"prompt_robustness_summary{tag}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved per-image results and summary to {out_dir}")
    return summary, rows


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

    assert PROMPTS["trained"] == ev.Q_CLASSIFY, "the 'trained' prompt must match the training question"
    with open(METADATA_PATH) as f:
        records = [r for r in json.load(f) if r["split"] == "test"]
    if args.limit:
        records = random.Random(args.seed).sample(records, min(args.limit, len(records)))
    print(f"Test images: {len(records)}")
    generate_fn = ev.make_generator(args.adapter_dir, args.batch_size)
    run(records, DATASET_ROOT, generate_fn, args.out_dir, B=args.bootstrap, tag=args.tag)


if __name__ == "__main__":
    main()
