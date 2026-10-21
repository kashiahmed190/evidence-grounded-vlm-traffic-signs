#!/usr/bin/env python3
"""Baseline A2 data: the joint training file restricted to the two classification tasks."""
import json, sys, os
from collections import Counter
src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("MLWA_DATASET_ROOT", "dataset"), "joint_train.jsonl")
dst = sys.argv[2] if len(sys.argv) > 2 else src.replace("joint_train", "cls_only_train")
keep = {"classify_full", "classify_gt_visible_crop"}
n = Counter()
with open(src) as f, open(dst, "w") as g:
    for line in f:
        e = json.loads(line)
        if e["task"] in keep:
            g.write(line); n[e["task"]] += 1
print("wrote", dst, dict(n))
