#!/usr/bin/env python3
"""Baseline A2 evaluation: classification-only LoRA adapter (strict parser, same as the joint model).
The adapter was never trained to localise, so 'predicted crop' uses the joint model's boxes."""
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--adapter-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--boxes-from", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--batch-size", type=int, default=32)
a = ap.parse_args()
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); sys.path.insert(0, a.code_dir)
import eval_rq3_rq4_rq5 as ev
from baselines_common import vlm_box_strings, with_fixed_boxes, test_records
recs = test_records(ev.DATASET_ROOT)
gen = with_fixed_boxes(ev.make_generator(a.adapter_dir, a.batch_size), vlm_box_strings(a.boxes_from, recs), ev.Q_VISIBLE)
ev.run_eval(recs, ev.DATASET_ROOT, gen, a.out_dir, B=1000, tag=a.tag)
