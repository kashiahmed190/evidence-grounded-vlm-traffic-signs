#!/usr/bin/env python3
"""Compare freshly generated per-image outputs with the ones the paper's numbers came from.

If the fresh run reproduces the model's raw answers, the reported results were produced by the
cited model + the saved adapters. Greedy decoding is deterministic, but batched bf16 kernels can
flip a handful of near-tie tokens, so we report the fraction of identical rows, not a yes/no.
"""
import argparse, json, os, sys

ap = argparse.ArgumentParser()
ap.add_argument("--orig", required=True, help="original results folder")
ap.add_argument("--fresh", required=True, help="fresh results folder")
ap.add_argument("--out", required=True)
a = ap.parse_args()

PAIRS = []
for s, (rq, gr, pr) in {0: ("", "_joint", ""), 1: ("_seed1", "_joint_seed1", "_seed1"), 2: ("_seed2", "_joint_seed2", "_seed2")}.items():
    PAIRS += [(f"seed{s} rq3_rq4_rq5", f"rq3_rq4_rq5_per_image{rq}.jsonl"),
              (f"seed{s} grounding", f"grounding_predictions_test{gr}.jsonl"),
              (f"seed{s} prompt_robustness", f"prompt_robustness_per_image{pr}.jsonl")]


def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


def flat(x, pre=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flat(v, f"{pre}{k}.")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from flat(v, f"{pre}{i}.")
    else:
        yield pre[:-1], x


def same(u, v):
    if isinstance(u, float) and isinstance(v, float):
        return abs(u - v) <= 1e-6
    return u == v


lines = []
for name, fn in PAIRS:
    o, f = load(os.path.join(a.orig, fn)), load(os.path.join(a.fresh, fn))
    if o is None or f is None:
        lines.append(f"{name}: SKIPPED (missing {'original' if o is None else 'fresh'} {fn})")
        continue
    if len(o) != len(f):
        lines.append(f"{name}: ROW COUNT DIFFERS original {len(o)} fresh {len(f)}")
        continue
    ident, fields = 0, {}
    for ro, rf in zip(o, f):
        do, df = dict(flat(ro)), dict(flat(rf))
        bad = [k for k in set(do) | set(df) if not same(do.get(k), df.get(k))]
        ident += not bad
        for k in bad:
            fields[k] = fields.get(k, 0) + 1
    lines.append(f"{name}: {ident}/{len(o)} rows identical ({100*ident/len(o):.2f}%)"
                 + ("" if ident == len(o) else f"; differing fields (top): {sorted(fields.items(), key=lambda x: -x[1])[:5]}"))
text = "\n".join(lines)
print(text)
open(a.out, "w").write(text + "\n")
