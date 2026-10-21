#!/usr/bin/env python3
"""Mean +- SD over seeds of the intervention controls -> CSV + LaTeX."""
import json, os, statistics as st, sys
d = sys.argv[1]; out = sys.argv[2]
runs = [json.load(open(os.path.join(d, f"intervention_summary_seed{s}.json"))) for s in (0, 1, 2)
        if os.path.exists(os.path.join(d, f"intervention_summary_seed{s}.json"))]
names = {"full": "Full image", "pred_crop": "Predicted crop", "rand_crop": "Random same-size crop",
         "rand_clean_crop": "Random same-size clean crop", "mask_pred": "Full image, predicted box masked",
         "mask_rand": "Full image, random same-size box masked"}
lines, csv = [], ["condition,acc_mean,acc_sd,diff_vs_pred_mean,diff_sd,n_seeds"]
for c, nm in names.items():
    acc = [100 * r["accuracy"][c]["est"] for r in runs]
    dif = [100 * r["paired_vs_pred_crop"][c]["est"] for r in runs if c in r["paired_vs_pred_crop"]]
    sd = lambda v: f"{st.stdev(v):.1f}" if len(v) > 1 else "--"
    dm = f"{st.mean(dif):+.1f} $\\pm$ {sd(dif)}" if dif else "--"
    lines.append(f"{nm} & {st.mean(acc):.1f} $\\pm$ {sd(acc)} & {dm} \\\\")
    csv.append(f"{c},{st.mean(acc):.2f},{sd(acc)},{st.mean(dif) if dif else ''},{sd(dif) if dif else ''},{len(runs)}")
tex = ("\\begin{tabular}{lcc}\n\\hline\n\\textbf{Condition} & \\textbf{Accuracy (\\%)} & \\textbf{Diff.\\ vs.\\ predicted crop (pts)} \\\\\n\\hline\n"
       + "\n".join(lines) + "\n\\hline\n\\end{tabular}\n")
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "intervention.tex"), "w").write(tex)
open(os.path.join(out, "intervention.csv"), "w").write("\n".join(csv) + "\n")
print(tex)
