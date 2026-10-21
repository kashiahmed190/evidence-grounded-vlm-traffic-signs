#!/usr/bin/env python3
"""Build the two baseline comparison tables (classification, localisation) as CSV + LaTeX.

  python make_baseline_tables.py --orig results --base ./outputs/baselines_results \
                                 --out ./outputs/baseline_tables
Missing runs are skipped (so you can build the table as results come in).
"""
import argparse, csv, json, os, statistics as st

ap = argparse.ArgumentParser()
ap.add_argument("--orig", required=True, help="folder with the joint-model results (paper)")
ap.add_argument("--base", required=True, help="folder with the baseline results")
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(d, name):
    for cand in (name, name.replace(".json", "_seed0.json")):   # uploaded copies use *_seed0
        p = os.path.join(d, cand)
        if os.path.exists(p):
            return json.load(open(p))
    return None


def many(d, pattern, seeds=(0, 1, 2)):
    out = [load(d, pattern.format(s=s)) for s in seeds]
    return [x for x in out if x is not None]


sfx = lambda s: "" if s == 0 else f"_seed{s}"
joint = [load(a.orig, f"rq3_rq4_rq5_summary{sfx(s)}.json") for s in (0, 1, 2)]
joint = [x for x in joint if x]
methods = [("Joint LoRA (this paper)", joint),
           ("Zero-shot Qwen2-VL-2B (no adapter)", many(a.base, "rq3_rq4_rq5_summary_zeroshot.json", (0,))),
           ("Classification-only LoRA", many(a.base, "rq3_rq4_rq5_summary_clsonly_seed{s}.json")),
           ("ResNet-50 (fine-tuned)", many(a.base, "rq3_rq4_rq5_summary_resnet50_seed{s}.json")),
           ("ViT-B/16 (fine-tuned)", many(a.base, "rq3_rq4_rq5_summary_vitb16_seed{s}.json"))]
CONDS = [("full", "Full image"), ("gt_crop", "GT crop"), ("pred_crop", "Pred. crop"),
         ("occluder_masked", "Occluder masked"), ("foliage_only", "Foliage only"), ("blank_gray", "Blank")]


def ms(vals):
    vals = [100 * v for v in vals]
    if len(vals) == 1:
        return f"{vals[0]:.1f}", None
    return f"{st.mean(vals):.1f}", f"{st.stdev(vals):.1f}"


rows_csv, tex = [], []
for name, runs in methods:
    if not runs:
        continue
    cells, csvrow = [], [name, len(runs)]
    for key, _ in CONDS:
        acc = [r["overall"][key]["acc"] for r in runs if key in r["overall"]]
        bal = [r["overall"][key]["bal"] for r in runs if key in r["overall"]]
        inv = [r["overall"][key].get("invalid_rate", 0) for r in runs if key in r["overall"]]
        if not acc:
            cells.append("--"); csvrow += ["", "", ""]; continue
        m, s = ms(acc)
        cells.append(f"{m} $\\pm$ {s}" if s else m)
        csvrow += [m, s or "", ms(bal)[0]]
    rows_csv.append(csvrow)
    tex.append(f"{name} & " + " & ".join(cells) + " \\\\")
# colour baselines (seed-0 VLM split, paper Section on colour baselines)
col = load(a.orig, "colour_baseline_summary.json")
if col:
    for nm, k in (("Histogram-kNN (colour only)", "histknn"), ("Mean-RGB (colour only)", "meanrgb")):
        f, g = col["overall"].get(f"{k}_full"), col["overall"].get(f"{k}_gt_crop")
        tex.append(f"{nm} & {100*f['acc']:.1f} & {100*g['acc']:.1f} & -- & -- & -- & -- \\\\")
        rows_csv.append([nm, 1, f"{100*f['acc']:.1f}", "", f"{100*f['bal']:.1f}", f"{100*g['acc']:.1f}", "", f"{100*g['bal']:.1f}"])
hdr = ["method", "n_runs"] + [x for k, _ in CONDS for x in (f"{k}_acc", f"{k}_sd", f"{k}_bal")]
with open(os.path.join(a.out, "baseline_classification.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(hdr); w.writerows(rows_csv)
open(os.path.join(a.out, "baseline_classification.tex"), "w").write(
    "\\begin{tabular}{l" + "c" * len(CONDS) + "}\n\\hline\n\\textbf{Method} & " +
    " & ".join(f"\\textbf{{{n}}}" for _, n in CONDS) + " \\\\\n\\hline\n" + "\n".join(tex) + "\n\\hline\n\\end{tabular}\n")

# ---------------- localisation ----------------
B = load(a.orig, "grounding_baseline_checks_joint.json")
joint_g = [load(a.orig, f"grounding_eval_summary_joint{sfx(s)}.json") for s in (0, 1, 2)]
joint_g = [g for g in joint_g if g]
loc_methods = [("Joint LoRA (this paper)", joint_g),
               ("Grounding-only LoRA", [x for x in [load(a.orig, "grounding_eval_summary.json")] if x]),
               ("Zero-shot Qwen2-VL-2B", [x for x in [load(a.base, "grounding_eval_summary_zeroshot.json")] if x])]


def loc_stats(g, task):
    if task == "occ":
        s = g["RQ1_occluder"]["all_occluded"]
    else:
        s = g["RQ2_visible"]["all"]
    return s["mean_iou"], s["acc@0.5"], s["no_box_rate"]


loc_csv, loc_tex = [], []
for name, runs in loc_methods:
    if not runs:
        continue
    cells, row = [], [name, len(runs)]
    for task in ("occ", "vis"):
        v = [loc_stats(g, task) for g in runs]
        iou = [x[0] for x in v]; a5 = [x[1] for x in v]; nb = [x[2] for x in v]
        sdi = f" $\\pm$ {st.stdev(iou):.3f}" if len(iou) > 1 else ""
        cells += [f"{st.mean(iou):.3f}{sdi}", f"{100*st.mean(a5):.1f}", f"{100*st.mean(nb):.1f}"]
        row += [round(st.mean(iou), 4), round(100 * st.mean(a5), 2), round(100 * st.mean(nb), 2)]
    loc_csv.append(row)
    loc_tex.append(f"{name} & " + " & ".join(cells) + " \\\\")
if B:
    for nm, key in (("Full-image box (trivial)", "full_image"), ("Level-prior box (trivial)", "level_prior")):
        occ = [B["occluder"][str(l)][key] for l in range(10, 90, 10)]
        vis = [B["visible"][str(l)][key] for l in range(0, 90, 10)]
        loc_tex.append(f"{nm} & {st.mean(occ):.3f} & -- & -- & {st.mean(vis):.3f} & -- & -- \\\\")
        loc_csv.append([nm, "", round(st.mean(occ), 4), "", "", round(st.mean(vis), 4), "", ""])
with open(os.path.join(a.out, "baseline_localisation.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["method", "n_runs", "occ_iou", "occ_acc@0.5", "occ_nobox_%", "vis_iou", "vis_acc@0.5", "vis_nobox_%"])
    w.writerows(loc_csv)
open(os.path.join(a.out, "baseline_localisation.tex"), "w").write(
    "\\begin{tabular}{lcccccc}\n\\hline\n\\textbf{Method} & \\textbf{Occ. IoU} & \\textbf{acc@0.5} & \\textbf{No box} & "
    "\\textbf{Vis. IoU} & \\textbf{acc@0.5} & \\textbf{No box} \\\\\n\\hline\n" + "\n".join(loc_tex) + "\n\\hline\n\\end{tabular}\n")
print(open(os.path.join(a.out, "baseline_classification.tex")).read())
print(open(os.path.join(a.out, "baseline_localisation.tex")).read())
