#!/usr/bin/env python3
"""Baseline A1: Qwen2-VL-2B-Instruct with NO adapter (zero-shot), same prompts, same test set.
Localisation via eval_grounding.py; classification via eval_rq3_rq4_rq5.run_eval with the lenient
keyword parser (the base model answers in sentences). Boxes for 'predicted crop' come from the
joint model, so this isolates the classifier."""
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--boxes-from", required=True, help="per-image jsonl of the joint seed-0 model")
ap.add_argument("--tag", default="_zeroshot")
ap.add_argument("--batch-size", type=int, default=32)
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, a.code_dir)

import peft                                           # make "load adapter" a no-op BEFORE importing the evals
class _NoAdapter:
    @staticmethod
    def from_pretrained(model, *args, **kw):
        return model
peft.PeftModel = _NoAdapter
import eval_grounding as eg
import eval_rq3_rq4_rq5 as ev
from baselines_common import keyword_parse, vlm_box_strings, with_fixed_boxes, test_records

os.makedirs(a.out_dir, exist_ok=True)
print("== zero-shot localisation (RQ1/RQ2 protocol)")
eg.OUTPUT_JSONL = os.path.join(a.out_dir, "grounding_predictions_test.jsonl")
eg.SUMMARY_JSON = os.path.join(a.out_dir, "grounding_eval_summary.json")
sys.argv = ["eval_grounding.py", "--adapter-dir", "none", "--tag", a.tag]
eg.main()

print("== zero-shot classification (lenient keyword parser)")
ev.parse_class = keyword_parse
recs = test_records(ev.DATASET_ROOT)
if a.limit:
    recs = recs[:a.limit]
gen = with_fixed_boxes(ev.make_generator("none", a.batch_size), vlm_box_strings(a.boxes_from, recs), ev.Q_VISIBLE)
ev.run_eval(recs, ev.DATASET_ROOT, gen, a.out_dir, B=1000, tag=a.tag)
