#!/usr/bin/env python3
"""Run eval_grounding.py but write into --out-dir instead of the hard-coded results folder."""
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--adapter-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--tag", default="_joint")
a = ap.parse_args()
sys.path.insert(0, a.code_dir)
import eval_grounding as eg
os.makedirs(a.out_dir, exist_ok=True)
eg.OUTPUT_JSONL = os.path.join(a.out_dir, "grounding_predictions_test.jsonl")
eg.SUMMARY_JSON = os.path.join(a.out_dir, "grounding_eval_summary.json")
sys.argv = ["eval_grounding.py", "--adapter-dir", a.adapter_dir, "--tag", a.tag]
eg.main()
