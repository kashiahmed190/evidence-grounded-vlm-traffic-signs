#!/usr/bin/env python3
"""Regenerate every results table of the MLWA paper from the raw per-seed summary JSONs
(inputs/) and check each number against the tables/text in the paper's .tex file (--tex).

Usage:  python3 make_tables.py --results-dir results --tex paper.tex --out outputs/paper_check
Outputs: tables/*.csv, tables/*.tex (regenerated tables), verification_report.txt
"""
import csv, json, math, os, re, statistics as st

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--results-dir", default=None, help="folder with the summary JSONs (default: ./inputs)")
ap.add_argument("--tex", required=True, help="paper .tex to check against")
ap.add_argument("--out", default=None, help="folder for regenerated tables + report (default: next to this script)")
args, _ = ap.parse_known_args()
HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.basename(HERE) == "code":
    HERE = os.path.dirname(HERE)
IN = os.path.abspath(args.results_dir) if args.results_dir else os.path.join(HERE, "inputs")
BASE = os.path.abspath(args.out) if args.out else HERE
OUT = os.path.join(BASE, "tables")
os.makedirs(OUT, exist_ok=True)
SEEDS = [0, 1, 2]


def J(name):
    """Load a JSON; seed-0 files are untagged on the HPC and *_seed0 in the uploaded copies."""
    for cand in (name, name.replace(".json", "_seed0.json")):
        p = os.path.join(IN, cand)
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(os.path.join(IN, name))


sfx = lambda s: "" if s == 0 else f"_seed{s}"
G = [J(f"grounding_eval_summary_joint{sfx(s)}.json") for s in SEEDS]
R = [J(f"rq3_rq4_rq5_summary{sfx(s)}.json") for s in SEEDS]
P = [J(f"prompt_robustness_summary{sfx(s)}.json") for s in SEEDS]
B = J("grounding_baseline_checks_joint.json")
C = J("colour_baseline_summary.json")
TEX = open(args.tex).read()

LEVELS = [10, 20, 30, 40, 50, 60, 70, 80]
mean = lambda x: sum(x) / len(x)
sd1 = lambda x: st.stdev(x)          # sample SD (ddof=1)
sd0 = lambda x: st.pstdev(x)         # population SD (ddof=0)

report, n_ok, n_bad = [], 0, 0


def say(s=""):
    report.append(s)
    print(s)


# ---------------------------------------------------------------- tex table parsing
def tex_table(label):
    """Return list of rows (list of cell strings) of the tabular after \\label{label}."""
    i = TEX.index("\\label{%s}" % label)
    body = TEX[i:TEX.index("\\end{tabular}", i)]
    body = body[body.index("\\hline"):]
    rows = []
    for line in body.split("\\\\"):
        line = re.sub(r"\\hline", "", line).strip()
        if not line or "&" not in line:
            continue
        rows.append([c.strip() for c in line.split("&")])
    return rows[1:]   # drop header row


NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?")


def cell_nums(cell):
    """Numbers in a tex cell, as (float, decimals, token). Handles $-$ and \\pm."""
    c = cell.replace("$-$", "-").replace("\\%", "").replace("$\\pm$", " ± ").replace("$\\geq$", " ")
    c = c.replace("$\\geq 0.0^{*}$", " 0.0* ")
    out = []
    for m in re.finditer(r"[-+]?\d+(?:\.\d+)?", c):
        t = m.group(0)
        out.append((float(t), len(t.split(".")[1]) if "." in t else 0, t))
    return out


def check(name, got, cell, tol_extra=0.0):
    """got: float (in the same units as the tex cell). cell: tex token (float, dec, str)."""
    global n_ok, n_bad
    v, dec, tok = cell
    if tok.lstrip("+-") == "100":
        ok = got >= 99.95
    else:
        ok = abs(got - v) <= 0.5 * 10 ** (-dec) + 1e-9 + tol_extra
    if ok:
        n_ok += 1
    else:
        n_bad += 1
        say(f"  MISMATCH {name}: paper {tok} vs recomputed {got:.4f}")
    return ok


def compare_row(table, rowname, tex_cells, expected):
    """expected: list of floats or None, aligned with all numbers found in tex_cells[1:]."""
    toks = []
    for c in tex_cells[1:]:
        toks += cell_nums(c)
    exp = [e for e in expected if e is not None]
    if len(toks) != len(exp):
        global n_bad
        n_bad += 1
        say(f"  STRUCTURE {table}/{rowname}: paper has {len(toks)} numbers, recomputed {len(exp)}  "
            f"(paper cells: {tex_cells[1:]})")
        return
    for k, (t, e) in enumerate(zip(toks, exp)):
        check(f"{table}/{rowname}[{k}]", e, t)


def write_csv(name, header, rows):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def pct(x):
    return None if x is None else 100 * x


# ================================================================= TABLE: occluder by level
say("=" * 70)
say("Table tab:occluder_by_level  (RQ1)")
rows_csv, tex_rows = [], tex_table("tab:occluder_by_level")
for i, lv in enumerate(LEVELS):
    m_iou = mean([g["RQ1_occluder"][str(lv)]["mean_iou"] for g in G])
    a5 = mean([g["RQ1_occluder"][str(lv)]["acc@0.5"] for g in G]) * 100
    a75 = mean([g["RQ1_occluder"][str(lv)]["acc@0.75"] for g in G]) * 100
    pr, fi = B["occluder"][str(lv)]["level_prior"], B["occluder"][str(lv)]["full_image"]
    exp = [m_iou, pr, fi, a5, a75]
    rows_csv.append([f"{lv}%"] + [round(e, 4) for e in exp])
    compare_row("occ", f"{lv}%", tex_rows[i], exp)
ao = [g["RQ1_occluder"]["all_occluded"] for g in G]
exp = [mean([a["mean_iou"] for a in ao]), mean([a["acc@0.5"] for a in ao]) * 100, mean([a["acc@0.75"] for a in ao]) * 100]
rows_csv.append(["All occluded"] + [round(e, 4) for e in exp])
compare_row("occ", "All", tex_rows[8], exp)
write_csv("occluder_by_level", ["level", "model_iou", "level_prior_iou", "full_image_iou", "acc@0.5_%", "acc@0.75_%"], rows_csv)
ious = [a["mean_iou"] for a in ao]
say(f"  RQ1 IoU per seed {[round(x, 4) for x in ious]}  mean {mean(ious):.4f}  SD(ddof=1) {sd1(ious):.4f}  SD(ddof=0) {sd0(ious):.4f}  (paper 0.952 ± 0.008)")
clean = [g["RQ1_occluder"]["clean_no_occlusion_accuracy"]["accuracy"] for g in G]
say(f"  clean 'no occlusion' accuracy per seed {[round(100*c,1) for c in clean]}  mean {100*mean(clean):.1f}  (paper 99.7; 100, 99.2, 100)")

# ================================================================= TABLE: visible by level
say("=" * 70)
say("Table tab:visible_by_level  (RQ2)")
tex_rows, rows_csv = tex_table("tab:visible_by_level"), []
for i, lv in enumerate([0] + LEVELS):
    v = [g["RQ2_visible"][str(lv)] for g in G]
    exp = [mean([x["mean_iou"] for x in v]), B["visible"][str(lv)]["level_prior"], B["visible"][str(lv)]["full_image"],
           mean([x["acc@0.5"] for x in v]) * 100, mean([x["mean_purity"] for x in v]) * 100]
    rows_csv.append([f"{lv}%"] + [round(e, 4) for e in exp])
    compare_row("vis", f"{lv}%", tex_rows[i], exp)
va = [g["RQ2_visible"]["all"] for g in G]
exp = [mean([x["mean_iou"] for x in va]), mean([x["acc@0.5"] for x in va]) * 100, mean([x["mean_purity"] for x in va]) * 100]
rows_csv.append(["All"] + [round(e, 4) for e in exp])
compare_row("vis", "All", tex_rows[9], exp)
write_csv("visible_by_level", ["level", "model_iou", "level_prior_iou", "full_image_iou", "acc@0.5_%", "purity_%"], rows_csv)
ious = [x["mean_iou"] for x in va]
pur = [x["mean_purity"] * 100 for x in va]
a75 = [x["acc@0.75"] * 100 for x in va]
say(f"  RQ2 IoU per seed {[round(x,4) for x in ious]} mean {mean(ious):.4f} SD1 {sd1(ious):.4f} SD0 {sd0(ious):.4f} (paper 0.949 ± 0.007)")
say(f"  RQ2 purity mean {mean(pur):.2f} SD1 {sd1(pur):.2f} SD0 {sd0(pur):.2f}  (paper 99.2 ± 0.3)")
say(f"  RQ2 acc@0.5 mean {mean([x['acc@0.5']*100 for x in va]):.1f} (paper 97.0); acc@0.75 mean {mean(a75):.1f} (paper 93.8)")
for cat, pap in [("crosswalk", 0.940), ("speedlimit", 0.955), ("stop", 0.942), ("trafficlight", 0.940)]:
    m = mean([g["RQ2_visible"]["by_category"][cat]["mean_iou"] for g in G])
    say(f"  class IoU {cat}: {m:.3f} (paper {pap:.3f}) {'ok' if abs(m-pap)<0.0005 else 'MISMATCH'}")
    n_ok += abs(m - pap) < 0.0005
    n_bad += abs(m - pap) >= 0.0005
lo = B["low_iou_visible"]
say(f"  low-IoU check (seed 0 file): count {lo['count']}/{lo['of']} = {100*lo['count']/lo['of']:.1f}% ; median purity {lo['median_purity']:.2f} ; median area ratio {lo['median_area_ratio']:.2f}  (paper 67, 3.0%, 0.92, 1.36)")
plv = [mean([g["RQ2_visible"][str(l)]["mean_purity"] for g in G]) * 100 for l in [10, 20, 30, 40, 50, 60, 70, 80]]
say(f"  min purity over levels 10-80 (3-seed mean) {min(plv):.2f}% (paper: >= 97.8%)")

# ================================================================= TABLE: classification conditions
say("=" * 70)
say("Table tab:classification_conditions  (RQ3/RQ4 + controls)")
conds = ["full", "gt_crop", "pred_crop", "occluder_masked", "foliage_only", "blank_gray"]
tex_rows, rows_csv = tex_table("tab:classification_conditions"), []
for i, c in enumerate(conds):
    a = [R[s]["overall"][c]["acc"] * 100 for s in SEEDS]
    b = [R[s]["overall"][c]["bal"] * 100 for s in SEEDS]
    rows_csv.append([c, round(mean(a), 2), round(sd1(a), 2), round(mean(b), 2), round(sd1(b), 2)])
    exp = [mean(a), sd1(a), mean(b), sd1(b)]
    if c == "blank_gray":                       # paper prints "12.05" and "25.0 ± 0.0"
        exp = [mean(a), mean(b), sd1(b)]
    compare_row("cls", c, tex_rows[i], exp)
write_csv("classification_conditions", ["condition", "acc_mean", "acc_sd", "bal_mean", "bal_sd"], rows_csv)
for c in ["blank_gray", "blank_black", "blank_white"]:
    say(f"  {c}: acc per seed {[round(R[s]['overall'][c]['acc']*100,2) for s in SEEDS]}")
say(f"  majority rate {R[0]['majority']['rate']*100:.1f}% (paper 62.2%)")

# ================================================================= TABLE: paired differences
say("=" * 70)
say("Table tab:paired_differences")
tex_rows, rows_csv = tex_table("tab:paired_differences"), []
for i, k in enumerate(["gt_crop - full", "pred_crop - gt_crop", "pred_crop - full"]):
    exp = []
    for s in SEEDS:
        d = R[s]["rq4"]["diffs"][k]
        exp += [d["diff"] * 100, d["lo"] * 100, d["hi"] * 100]
    rows_csv.append([k] + [round(e, 2) for e in exp])
    compare_row("paired", k, tex_rows[i], exp)
write_csv("paired_differences", ["difference"] + [f"seed{s}_{x}" for s in SEEDS for x in ("diff", "lo", "hi")], rows_csv)
for k in ["gt_crop - full", "pred_crop - gt_crop", "pred_crop - full"]:
    d = [R[s]["rq4"]["diffs"][k]["diff"] * 100 for s in SEEDS]
    say(f"  {k}: mean {mean(d):.2f} ± {sd1(d):.2f}   (paper: gt-full -1.67 ± 0.62; pred-gt -1.23 ± 0.92; pred-full -2.90 ± 1.13)")

# purity split
say("  purity split of predicted crops (paper: >=0.95 -> 96.3% all seeds, n~2100; <0.95 -> 84.9/76.6/74.0%, n 146/197/73):")
for s in SEEDS:
    hi = R[s]["rq4"]["purity >= 0.95 (clean evidence)"]
    lo_ = R[s]["rq4"]["purity <  0.95 (some occluder inside)"]
    say(f"    seed {s}: >=0.95 n={hi['n']} acc={100*hi['acc']:.1f}% | <0.95 n={lo_['n']} acc={100*lo_['acc']:.1f}% | mean purity {100*R[s]['rq4']['mean_purity']:.1f}% | no usable box {R[s]['rq4']['no_usable_box']}")

# ================================================================= TABLE: accuracy by occlusion level
say("=" * 70)
say("Table tab:accuracy_by_occlusion")
tex_rows, rows_csv = tex_table("tab:accuracy_by_occlusion"), []
for i, c in enumerate(["full", "gt_crop", "pred_crop", "occluder_masked", "foliage_only"]):
    lv = [0] + LEVELS if c in ("full", "gt_crop", "pred_crop") else LEVELS
    exp = [mean([R[s]["by_level"][c][str(l)]["acc"] for s in SEEDS]) * 100 for l in lv]
    rows_csv.append([c] + [round(e, 2) for e in exp])
    compare_row("by_level", c, tex_rows[i], exp)
write_csv("accuracy_by_level", ["condition", "0%", "10%", "20%", "30%", "40%", "50%", "60%", "70%", "80%"], rows_csv)

# ================================================================= TABLE: accuracy by area
say("=" * 70)
say("Table tab:accuracy_by_area  (RQ5)")
tex_rows, rows_csv = tex_table("tab:accuracy_by_area"), []
edges = [f"{i/10:.1f}--{(i+1)/10:.1f}" for i in range(10)]
for b in range(10):
    n = R[0]["rq5"]["gt_crop"]["groups"]["ALL"]["n"][b]
    cells = tex_rows[b]
    if n == 0:
        say(f"  bin {edges[b]}: n=0 -> '--' in paper: {'ok' if cells[1].strip()=='0' else 'CHECK'}")
        rows_csv.append([edges[b], 0, "", "", "", ""])
        n_ok += 1
        continue
    ns = [R[s]["rq5"]["gt_crop"]["groups"]["ALL"]["n"][b] for s in SEEDS]
    g_ = [R[s]["rq5"]["gt_crop"]["groups"]["ALL"]["acc"][b] * 100 for s in SEEDS]
    p_ = [R[s]["rq5"]["pred_crop"]["groups"]["ALL"]["acc"][b] * 100 for s in SEEDS]
    exp = [ns[0], mean(g_), sd1(g_), mean(p_), sd1(p_)]
    rows_csv.append([edges[b], ns[0], round(mean(g_), 2), round(sd1(g_), 2), round(mean(p_), 2), round(sd1(p_), 2)])
    # paper prints "100" without SD when SD==0
    toks = [t for c in cells[1:] for t in cell_nums(c)]
    e2 = [exp[0]] + ([exp[1]] if sd1(g_) < 1e-9 else exp[1:3]) + ([exp[3]] if sd1(p_) < 1e-9 else exp[3:5])
    compare_row("area", edges[b], cells, e2)
write_csv("accuracy_by_area", ["area_bin", "n_gt", "gt_acc_mean", "gt_acc_sd", "pred_acc_mean", "pred_acc_sd"], rows_csv)
lowest_gt = min(mean([R[s]["rq5"]["gt_crop"]["groups"]["ALL"]["acc"][b] for s in SEEDS]) for b in range(9) if R[0]["rq5"]["gt_crop"]["groups"]["ALL"]["n"][b] > 0) * 100
say(f"  lowest ground-truth-crop bin accuracy (3-seed mean) {lowest_gt:.1f}% (paper 93.6%)")
for s in SEEDS:
    r = R[s]["rq5"]["gt_crop"]["groups"]["ALL"]
    say(f"  seed {s}: ALL threshold {r['threshold']}  (min bin acc over n>=10: "
        f"{min(a for a, n in zip(r['acc'], r['n']) if a is not None and n >= 10)*100:.1f}%)")

# ================================================================= TABLE: thresholds
say("=" * 70)
say("Table tab:class_thresholds")
tex_rows, rows_csv = tex_table("tab:class_thresholds"), []
for i, (key, name) in enumerate([("speedlimit", "Speed limit"), ("crosswalk", "Crosswalk"), ("stop", "Stop"),
                                 ("trafficlight", "Traffic light"), ("ALL", "All classes")]):
    cells = tex_rows[i]
    row = [name]
    for s in SEEDS:
        t = R[s]["rq5"]["gt_crop"]["groups"][key]["threshold"]
        mine = "≥0.0*" if t["censored"] else f"≥{t['threshold']:.1f}"
        paper = cells[1 + s].replace("$", "").replace("\\geq", "≥").replace("^{*}", "*").replace(" ", "")
        ok = mine == paper
        n_ok += ok
        n_bad += not ok
        if not ok:
            say(f"  MISMATCH threshold {name} seed {s}: paper {paper} vs recomputed {mine}")
        row.append(mine)
    accs = [R[s]["rq5"]["gt_crop"]["groups"][key]["acc"][0] * 100 for s in SEEDS]
    n0 = R[0]["rq5"]["gt_crop"]["groups"][key]["n"][0]
    toks = cell_nums(cells[4]) + cell_nums(cells[5])
    check(f"thr/{name}/acc", mean(accs), toks[-2]) if len(toks) >= 2 else None
    check(f"thr/{name}/n", n0, toks[-1])
    row += [round(mean(accs), 1), n0]
    rows_csv.append(row)
write_csv("class_thresholds", ["class", "seed0", "seed1", "seed2", "acc_smallest_bin_mean_%", "n_smallest_bin"], rows_csv)

# ================================================================= controls (text)
say("=" * 70)
say("Controls (text claims)")
for s in SEEDS:
    f = R[s]["controls"]["foliage_only"]
    tl = dict(f)["trafficlight"] if "trafficlight" in dict(f) else None
    say(f"  seed {s}: foliage_only top answers {f} -> trafficlight {tl}/1992 = {100*tl/1992:.1f}%  (paper: 1,750 / 1,753 / 1,829; 88-92%)")
    say(f"           blank answers {R[s]['controls']['blank_gray']} {R[s]['controls']['blank_black']} {R[s]['controls']['blank_white']}")
fo80 = [R[s]["by_level"]["foliage_only"]["80"]["acc"] * 100 for s in SEEDS]
say(f"  foliage-only at 80%: per seed {[round(x,1) for x in fo80]} (paper 35-43%)")
say(f"  trafficlight share of test images: check with class counts -> paper 12.0% (blank accuracy = {R[0]['overall']['blank_gray']['acc']*100:.2f}%)")

# ================================================================= colour baselines
say("=" * 70)
say("Table tab:class_recall (seed 0 vs colour baselines)")
tex_rows, rows_csv = tex_table("tab:class_recall"), []
for i, (k, nm) in enumerate([("crosswalk", "Crosswalk"), ("speedlimit", "Speed limit"), ("stop", "Stop"), ("trafficlight", "Traffic light")]):
    exp = [x * 100 for x in C["recall_gt_crop"][k]]
    rows_csv.append([nm] + [round(e, 1) for e in exp])
    compare_row("recall", nm, tex_rows[i], exp)
write_csv("class_recall", ["class", "vlm", "hist_knn", "mean_rgb"], rows_csv)
o = C["overall"]
say(f"  hist-kNN gt crop {o['histknn_gt_crop']['acc']*100:.1f}% / bal {o['histknn_gt_crop']['bal']*100:.1f}% (paper 91.2/82.4); full {o['histknn_full']['acc']*100:.1f}% (paper 93.4); mean-RGB gt crop {o['meanrgb_gt_crop']['acc']*100:.1f}% (paper 62.3); VLM gt crop {o['gt_crop']['acc']*100:.1f}/{o['gt_crop']['bal']*100:.1f} (paper 96.5/94.1); VLM full {o['full']['acc']*100:.1f} (paper 97.5)")

say("=" * 70)
say("Table tab:histogram_by_area")
tex_rows, rows_csv = tex_table("tab:histogram_by_area"), []
bins = [b for b in C["by_area"] if b["n"] > 0]
if len(bins) != len(tex_rows):
    say(f"  STRUCTURE: {len(bins)} non-empty bins vs {len(tex_rows)} paper rows")
for b, cells in zip(bins, tex_rows):
    d = b["vlm_minus_histknn"]
    exp = [b["n"], b["gt_crop"][0] * 100, b["histknn_gt_crop"][0] * 100, d["diff"] * 100, d["lo"] * 100, d["hi"] * 100]
    rows_csv.append([b["bin"]] + [round(e, 2) for e in exp])
    compare_row("hist", f"bin{b['bin']}", cells, exp)
    excl = d["lo"] > 0 or d["hi"] < 0
    rows_csv[-1].append("CI excludes 0" if excl else "CI includes 0")
write_csv("histogram_by_area", ["bin", "n", "vlm_%", "hist_knn_%", "diff_pp", "lo", "hi", "note"], rows_csv)
say(f"  bins whose CI excludes 0: {[b['bin'] for b in bins if b['vlm_minus_histknn']['lo']>0 or b['vlm_minus_histknn']['hi']<0]} (paper: 0.0-0.1, 0.3-0.4, clean)")

# ================================================================= prompt robustness
say("=" * 70)
say("Table tab:prompt_robustness")
tex_rows, rows_csv = tex_table("tab:prompt_robustness"), []
order = ["trained", "ds_1", "ds_2", "ds_3", "ds_4", "gem_1", "gem_2", "gem_3", "gem_4"]
for i, p in enumerate(order):
    exp = []
    for cond in ("full", "gt_crop"):
        exp.append(mean([P[s]["results"][cond][p]["acc"] for s in SEEDS]) * 100)
        exp.append(mean([P[s]["results"][cond][p]["invalid"] for s in SEEDS]) * 100)
    rows_csv.append([p] + [round(e, 3) for e in exp])
    cells = tex_rows[i]
    # paper prints the prompt text in the first cell, which can contain digits ("0.75" etc.) -> compare only cols 1-4
    compare_row("prompt", p, [cells[0]] + cells[1:], exp)
write_csv("prompt_robustness", ["prompt", "full_acc_%", "full_invalid_%", "gtcrop_acc_%", "gtcrop_invalid_%"], rows_csv)
for cond, pap in (("full", 97.71), ("gt_crop", 96.22)):
    m = mean([P[s]["results"][cond]["_unseen"]["mean_strict"] for s in SEEDS]) * 100
    lenient = mean([P[s]["results"][cond]["_unseen"]["mean_lenient"] for s in SEEDS]) * 100
    say(f"  unseen-prompt mean strict ({cond}): {m:.2f}% (paper {pap}); lenient-strict gap {lenient-m:.3f} pt (paper < 0.02)")
    check(f"unseen/{cond}", m, (pap, 2, str(pap)))
dd = {}
for cond in ("full", "gt_crop"):
    dd[cond] = [(P[s]["results"][cond]["trained"]["acc"] - P[s]["results"][cond]["ds_2"]["acc"]) * 100 for s in SEEDS]
    say(f"  'Do you know...' loss vs trained ({cond}): {[round(x,1) for x in dd[cond]]} (paper full 1.1/3.5/2.5; crop 0.5/1.8/0.8)")
say(f"  max invalid rate of ds_2 (full): {max(P[s]['results']['full']['ds_2']['invalid'] for s in SEEDS)*100:.1f}% (paper up to 3.2%)")
mx_full = max(abs(mean([P[s]['results']['full'][p]['acc'] for s in SEEDS]) - mean([P[s]['results']['full']['trained']['acc'] for s in SEEDS])) * 100 for p in order if p not in ("trained", "ds_2"))
mx_crop = max(abs(mean([P[s]['results']['gt_crop'][p]['acc'] for s in SEEDS]) - mean([P[s]['results']['gt_crop']['trained']['acc'] for s in SEEDS])) * 100 for p in order if p not in ("trained", "ds_2"))
say(f"  other 7 prompts: max drop vs trained: full {mx_full:.2f} pt (paper <=0.7), crop {mx_crop:.2f} pt (paper <=0.4)")

# ================================================================= cross-check against seed_aggregate.json
say("=" * 70)
say("Cross-check: recomputed 3-seed means vs seed_aggregate.json (the file earlier numbers came from)")
agg = J("seed_aggregate.json") if os.path.exists(os.path.join(IN, "seed_aggregate.json")) else {"classification_accuracy": []}
for row in agg["classification_accuracy"]:
    lab = row["label"]
    key = {"full": "full", "gt_crop": "gt_crop", "pred_crop": "pred_crop", "occluder_masked": "occluder_masked", "foliage_only": "foliage_only"}.get(lab)
    if key:
        mine = mean([R[s]["overall"][key]["acc"] * 100 for s in SEEDS])
        theirs = row["agg"]
        tm = theirs.get("mean") if isinstance(theirs, dict) else None
        say(f"  {lab}: recomputed {mine:.2f}; aggregate file {theirs}")

# ================================================================= summary
say("=" * 70)
say(f"CHECKED {n_ok + n_bad} numbers against the paper: {n_ok} match, {n_bad} mismatch")
open(os.path.join(BASE, "verification_report.txt"), "w").write("\n".join(report) + "\n")
