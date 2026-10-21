#!/usr/bin/env python3
"""Run grounding_baseline_checks.py on the fresh seed-0 predictions, writing into --out-dir."""
import argparse, os, sys
ap = argparse.ArgumentParser()
ap.add_argument("--code-dir", required=True)
ap.add_argument("--pred", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--tag", default="_joint")
a = ap.parse_args()
sys.path.insert(0, a.code_dir)
import grounding_baseline_checks as gb
gb.OUT_JSON = os.path.join(a.out_dir, "grounding_baseline_checks.json")
sys.argv = ["grounding_baseline_checks.py", "--pred", a.pred, "--tag", a.tag]
gb.main()
