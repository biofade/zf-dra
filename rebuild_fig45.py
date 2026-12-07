# -*- coding: utf-8 -*-
"""Rebuild manuscript Figures 4 and 5 from the benchmark result tables, with a
high-contrast palette, and place them into the document at the correct parts."""
import os
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = (r"F:\DSH_Galatea\Affinity_Intelligence\BINDERRANK_INDUSTRIAL_BENCHMARK\results")
MAN = os.path.join(BASE, "SUBMISSION_PACKAGE", "01_manuscript", "ZF-DRA_Manuscript.docx")

BLUE, ORANGE, GREY, LIGHT = "#0072B2", "#D55E00", "#7A7A7A", "#9AA4B2"

MAC = pd.read_csv(os.path.join(R, "MACRO_BUDGET_CURVES_N1_39.csv"))
CEIL = pd.read_csv(os.path.join(R, "CEILING_ANALYSIS.csv"))
THR = pd.read_csv(os.path.join(R, "ABSOLUTE_KD_THRESHOLD_RESULTS.csv"))
SAV = pd.read_csv(os.path.join(R, "EXPERIMENTAL_BUDGET_SAVING.csv"))

cohorts = [c for c in MAC.cohort.unique()][:2]
print("cohorts:", cohorts)

fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.6))

# ---- 4a: expected head hits vs budget
for ax, coh in zip(axes[0], cohorts):
    g = MAC[MAC.cohort == coh]
    for meth, colour, style in [("ipSAE q25", BLUE, "-"), ("ZF-DRA", ORANGE, "-")]:
        s = g[g.method == meth].sort_values("N")
        if s.empty:
            continue
        ax.plot(s.N, s.hits, style, marker="o", ms=2.4, lw=1.6, color=colour,
                label="incumbent q25" if meth == "ipSAE q25" else "composite")
    c = g.sort_values("N").groupby("N").ceiling_n.mean()
    ax.plot(c.index, c.values, "--", color=GREY, lw=1.1, label="ceiling")
    ax.set_title(coh, fontsize=8)
    ax.set_xlabel("budget per target", fontsize=7)
    ax.set_ylabel("hits on the matched cohort", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(labelsize=6)
    ax.spines[["top", "right"]].set_visible(False)

# ---- 4b: relative attainment
ax = axes[1][0]
for meth, colour, lab in [("ipSAE q25", BLUE, "incumbent q25"), ("ZF-DRA", ORANGE, "composite")]:
    for coh, ls in zip(cohorts, ["-", "--"]):
        s = MAC[(MAC.cohort == coh) & (MAC.method == meth)].sort_values("N")
        if s.empty:
            continue
        ax.plot(s.N, s.hit_rate, ls, color=colour, lw=1.5,
                label=f"{lab} ({coh.split()[0]})")
ax.set_xlabel("total budget N", fontsize=7)
ax.set_ylabel("hit rate (hits per design assayed)", fontsize=7)
ax.tick_params(labelsize=6)
ax.legend(fontsize=5, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

# ---- 5a: hits at a fixed budget as a function of the affinity threshold
ax = axes[1][1]
for meth, colour, lab in [("ipSAE q25", BLUE, "incumbent q25"), ("ZF-DRA", ORANGE, "composite")]:
    s = THR[(THR.method == meth) & (THR.budget == 20)]
    if s.empty:
        continue
    g = s.groupby("threshold").hits.mean().sort_index()
    ax.plot(range(len(g)), g.values, "-o", ms=2.6, lw=1.5, color=colour, label=lab)
    ax.set_xticks(range(len(g)))
    ax.set_xticklabels([str(t) for t in g.index], fontsize=5, rotation=45)
ax.set_xlabel("Kd threshold (nM)", fontsize=7)
ax.set_ylabel("expected hits at budget 20", fontsize=7)
ax.tick_params(labelsize=6)
ax.legend(fontsize=6, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
tmp4 = os.path.join(BASE, "reviewer", "Fig4_composed.svg")
fig.savefig(tmp4, format="svg")
fig.savefig(tmp4.replace(".svg",".png"), dpi=300)
plt.close(fig)

# ---- Figure 5 proper: threshold (a) and budget saving (b)
fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0))
for ax, coh in zip(axes[0], [c for c in THR.cohort.unique()][:2]):
    for meth, colour, lab in [("ipSAE q25", BLUE, "incumbent q25"), ("ZF-DRA", ORANGE, "composite")]:
        s = THR[(THR.cohort == coh) & (THR.method == meth) & (THR.budget == 20)]
        if s.empty:
            continue
        g = s.groupby("threshold").hits.mean().sort_index()
        ax.plot(range(len(g)), g.values, "-o", ms=2.4, lw=1.5, color=colour, label=lab)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels([str(t) for t in g.index], fontsize=5, rotation=45)
    ax.set_title(coh, fontsize=8)
    ax.set_xlabel("Kd threshold (nM)", fontsize=7)
    ax.set_ylabel("expected hits, budget 20", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    ax.tick_params(labelsize=6)
    ax.spines[["top", "right"]].set_visible(False)

ax = axes[1][0]
for meth, colour, lab in [("ipSAE q25", BLUE, "incumbent q25"), ("ZF-DRA", ORANGE, "composite")]:
    s = SAV[SAV.method == meth]
    if s.empty:
        continue
    g = s.groupby("budget").hits.mean().sort_index()
    ax.plot(g.index, g.values, "-o", ms=2.4, lw=1.5, color=colour, label=lab)
ax.set_xlabel("budget per target", fontsize=7)
ax.set_ylabel("head hits", fontsize=7)
ax.tick_params(labelsize=6)
ax.legend(fontsize=6, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1][1]
for coh, colour in zip([c for c in SAV.cohort.unique()][:2], [BLUE, ORANGE]):
    s = SAV[(SAV.cohort == coh) & (SAV.method == "ZF-DRA")]
    if s.empty:
        continue
    g = s.groupby("budget").relative_gain.mean().sort_index()
    ax.plot(g.index, g.values, "-o", ms=2.4, lw=1.5, color=colour, label=coh)
ax.axhline(0, color=GREY, lw=0.8, ls=":")
ax.set_xlabel("budget per target", fontsize=7)
ax.set_ylabel("relative gain over q25", fontsize=7)
ax.tick_params(labelsize=6)
ax.legend(fontsize=6, frameon=False)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
tmp5 = os.path.join(BASE, "reviewer", "Fig5_composed.svg")
fig.savefig(tmp5, format="svg")
fig.savefig(tmp5.replace(".svg",".png"), dpi=300)
plt.close(fig)

# ---- replace the correct parts: figure order image3/4, 5/6, 7/8, 9/10, 11/12
