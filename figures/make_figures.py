#!/usr/bin/env python3
"""Paper figures from the per-seed summary JSONs (vector PDF + PNG preview, IEEEtran column widths).
  python make_figures.py --results-dir results --out ./outputs/figures_out
Works on the HPC results folder (untagged seed 0) or on the uploaded copies (*_seed0)."""
import argparse, json, os
import warnings
import numpy as np
warnings.filterwarnings("ignore", category=RuntimeWarning)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--results-dir", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
SEEDS = [0, 1, 2]
sfx = lambda s: "" if s == 0 else f"_seed{s}"


def load(name):
    for cand in (name, name.replace(".json", "_seed0.json")):
        p = os.path.join(a.results_dir, cand)
        if os.path.exists(p):
            return json.load(open(p))
    raise FileNotFoundError(name)


R = [load(f"rq3_rq4_rq5_summary{sfx(s)}.json") for s in SEEDS]
G = [load(f"grounding_eval_summary_joint{sfx(s)}.json") for s in SEEDS]
B = load("grounding_baseline_checks_joint.json")
C = load("colour_baseline_summary.json")

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8,
                     "axes.titlesize": 8, "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.spines.top": False,
                     "axes.spines.right": False, "lines.linewidth": 1.2, "lines.markersize": 3.5})
INK, GRID = "#0b0b0b", "#dcdcd8"
# categorical slots 1-5 of the reference palette, fixed order; markers/line styles make it grayscale-safe
BLUE, ORANGE, AQUA, GOLD, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"
W1, W2 = 3.5, 7.16
LV = [10, 20, 30, 40, 50, 60, 70, 80]
mean = lambda x: np.mean(x, axis=0)
sd = lambda x: np.std(x, axis=0, ddof=1)


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.5)


def save(fig, name):
    fig.savefig(os.path.join(a.out, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(a.out, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


# ------------------------------------------------------------------ Fig: localisation (double column, 2 panels)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(W2, 2.2))
occ = np.array([[g["RQ1_occluder"][str(l)]["mean_iou"] for l in LV] for g in G])
vis = np.array([[g["RQ2_visible"][str(l)]["mean_iou"] for l in LV] for g in G])
for y, c, m, ls, lab in ((occ, BLUE, "o", "-", "Occluder: model"), (vis, ORANGE, "s", "-", "Visible region: model")):
    a1.plot(LV, mean(y), color=c, marker=m, ls=ls, label=lab)
    a1.fill_between(LV, mean(y) - sd(y), mean(y) + sd(y), color=c, alpha=0.15, lw=0)
a1.plot(LV, [B["occluder"][str(l)]["level_prior"] for l in LV], color=BLUE, ls=":", marker="o", mfc="none", label="Occluder: level prior")
a1.plot(LV, [B["visible"][str(l)]["level_prior"] for l in LV], color=ORANGE, ls=":", marker="s", mfc="none", label="Visible region: level prior")
a1.set_xlabel("Occlusion level (%)"); a1.set_ylabel("Mean IoU"); a1.set_ylim(0.3, 1.02); a1.set_xticks(LV)
a1.legend(frameon=False, loc="lower right", fontsize=6.5); style(a1); a1.set_title("(a) Localisation accuracy", loc="left")
pur = np.array([[100 * g["RQ2_visible"][str(l)]["mean_purity"] for l in LV] for g in G])
a5 = np.array([[100 * g["RQ2_visible"][str(l)]["acc@0.5"] for l in LV] for g in G])
for y, c, m, lab in ((pur, AQUA, "^", "Purity of predicted visible box"), (a5, MAGENTA, "D", "Visible-region acc@0.5")):
    a2.plot(LV, mean(y), color=c, marker=m, label=lab)
    a2.fill_between(LV, mean(y) - sd(y), mean(y) + sd(y), color=c, alpha=0.15, lw=0)
a2.set_xlabel("Occlusion level (%)"); a2.set_ylabel("Percent"); a2.set_ylim(85, 100.5); a2.set_xticks(LV)
a2.legend(frameon=False, loc="lower right", fontsize=6.5); style(a2); a2.set_title("(b) Predicted visible region is clean", loc="left")
fig.tight_layout(); save(fig, "fig_localisation")

# ------------------------------------------------------------------ Fig: accuracy by occlusion level (single column, 2 panels)
def lvl(cond, levels):
    return np.array([[100 * r["by_level"][cond][str(l)]["acc"] for l in levels] for r in R])
fig, (t, b) = plt.subplots(2, 1, figsize=(W1, 3.5), sharex=True, gridspec_kw={"height_ratios": [1.15, 1]})
L0 = [0] + LV
for cond, c, m, ls, lab, lv in (("full", BLUE, "o", "-", "Full image", L0), ("gt_crop", ORANGE, "s", "-", "Ground-truth crop", L0),
                                ("pred_crop", AQUA, "^", "--", "Predicted crop", L0), ("occluder_masked", GOLD, "D", "-.", "Occluder masked", LV)):
    y = lvl(cond, lv)
    t.plot(lv, mean(y), color=c, marker=m, ls=ls, label=lab)
    t.fill_between(lv, mean(y) - sd(y), mean(y) + sd(y), color=c, alpha=0.13, lw=0)
t.set_ylabel("Accuracy (%)"); t.set_ylim(82, 100.5); t.legend(frameon=False, ncol=2, loc="lower left", fontsize=6.5); style(t)
t.set_title("(a) Sign evidence present", loc="left")
y = lvl("foliage_only", LV)
b.plot(LV, mean(y), color=MAGENTA, marker="v", label="Foliage only (control)")
b.fill_between(LV, mean(y) - sd(y), mean(y) + sd(y), color=MAGENTA, alpha=0.15, lw=0)
b.axhline(100 * R[0]["majority"]["rate"], color=INK, ls=":", lw=0.9); b.text(10, 100 * R[0]["majority"]["rate"] + 2, "majority class (62.2%)", fontsize=6.5)
b.axhline(100 * R[0]["overall"]["blank_gray"]["acc"], color=INK, ls="--", lw=0.9); b.text(10, 100 * R[0]["overall"]["blank_gray"]["acc"] - 7, "blank image (12.0%)", fontsize=6.5)
b.set_ylim(0, 72); b.set_xlabel("Occlusion level (%)"); b.set_ylabel("Accuracy (%)"); b.set_xticks(L0); b.legend(frameon=False, loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=6.5); style(b)
b.set_title("(b) Sign-free controls", loc="left")
fig.tight_layout(); save(fig, "fig_accuracy_by_level")

# ------------------------------------------------------------------ Fig: accuracy by crop area (single column)
edges = np.arange(10) * 10 + 5
def area(cond):
    g = [r["rq5"][cond]["groups"]["ALL"] for r in R]
    n = np.array(g[0]["n"])
    y = np.array([[np.nan if (v is None or nn < 10) else 100 * v for v, nn in zip(x["acc"], x["n"])] for x in g])
    return y, n
fig, ax = plt.subplots(figsize=(W1, 2.4))
for cond, c, m, ls, lab in (("gt_crop", ORANGE, "s", "-", "Ground-truth crop"), ("pred_crop", AQUA, "^", "--", "Predicted crop")):
    y, n = area(cond)
    ax.plot(edges, np.nanmean(y, 0), color=c, marker=m, ls=ls, label=lab)
    ax.fill_between(edges, np.nanmean(y, 0) - np.nanstd(y, 0, ddof=1), np.nanmean(y, 0) + np.nanstd(y, 0, ddof=1), color=c, alpha=0.13, lw=0)
hk = [(b_["bin"], 100 * b_["histknn_gt_crop"][0]) for b_ in C["by_area"] if b_["n"] >= 10]
ax.plot([edges[i] for i, _ in hk], [v for _, v in hk], color=INK, ls=":", marker="x", label="Histogram-kNN, GT crop (seed 0)")
ax.axhline(100 * R[0]["majority"]["rate"], color=GRID, lw=1.2); ax.text(2, 100 * R[0]["majority"]["rate"] + 1.5, "majority class", fontsize=6.5, color="#52514e")
ax.set_xlabel("Area of the crop given to the model (% of image)"); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(55, 101); ax.set_xlim(0, 100)
ax.set_xticks(np.arange(0, 101, 10)); ax.legend(frameon=False, loc="center right", bbox_to_anchor=(1, 0.38), fontsize=6.5); style(ax)
fig.tight_layout(); save(fig, "fig_accuracy_by_area")

# ------------------------------------------------------------------ Fig: per-class recall vs colour baselines (single column)
cls = ["crosswalk", "speedlimit", "stop", "trafficlight"]; nm = ["Crosswalk", "Speed limit", "Stop", "Traffic light"]
rec = {k: [100 * C["recall_gt_crop"][c][i] for c in cls] for i, k in enumerate(["VLM (seed 0)", "Histogram-kNN", "Mean RGB"])}
fig, ax = plt.subplots(figsize=(W1, 2.3)); w = 0.26; x = np.arange(4)
for i, (k, c, h) in enumerate(zip(rec, (BLUE, ORANGE, AQUA), ("", "//", ".."))):
    bars = ax.bar(x + (i - 1) * w, rec[k], w * 0.92, color=c, label=k, hatch=h, edgecolor="white", lw=0.4)
    for r_, v in zip(bars, rec[k]):
        ax.text(r_.get_x() + r_.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", fontsize=6, color=INK)
ax.set_xticks(x); ax.set_xticklabels(nm); ax.set_ylabel("Recall on GT crops (%)"); ax.set_ylim(0, 112)
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=6.5); style(ax)
fig.tight_layout(); save(fig, "fig_class_recall")

# ------------------------------------------------------------------ Fig: purity split of predicted crops (single column)
fig, ax = plt.subplots(figsize=(W1, 2.2)); w = 0.34; x = np.arange(3)
hi = [100 * r["rq4"]["purity >= 0.95 (clean evidence)"]["acc"] for r in R]; lo = [100 * r["rq4"]["purity <  0.95 (some occluder inside)"]["acc"] for r in R]
nhi = [r["rq4"]["purity >= 0.95 (clean evidence)"]["n"] for r in R]; nlo = [r["rq4"]["purity <  0.95 (some occluder inside)"]["n"] for r in R]
b1 = ax.bar(x - w / 2, hi, w * 0.92, color=BLUE, label="Purity $\\geq$ 0.95", edgecolor="white")
b2 = ax.bar(x + w / 2, lo, w * 0.92, color=ORANGE, label="Purity $<$ 0.95", hatch="//", edgecolor="white")
for bars, vals, ns in ((b1, hi, nhi), (b2, lo, nlo)):
    for r_, v, n in zip(bars, vals, ns):
        ax.text(r_.get_x() + r_.get_width() / 2, v + 2.5, f"{v:.1f}\n(n={n})", ha="center", fontsize=6, color=INK)
ax.set_xticks(x); ax.set_xticklabels([f"Seed {s}" for s in SEEDS]); ax.set_ylabel("Accuracy on predicted crops (%)"); ax.set_ylim(0, 118)
ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.14), fontsize=6.5); style(ax)
fig.tight_layout(); save(fig, "fig_purity_split")
