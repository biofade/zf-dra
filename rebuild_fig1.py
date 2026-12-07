# -*- coding: utf-8 -*-
"""Regenerate Figure 1 (cohort flow and budget curve)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
g = C.groupby("target")
C["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))
C["zf"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2
T = sorted(C.target.unique())
STEPS = [("released campaign", "1,440 / 16"), ("assayed", "1,333 / 16"), ("non-control", "1,308 / 16"),
         ("binding call", "1,242 / 15"), ("binding-positive", "337 / 14"), ("quantitative label", "308 / 14"),
         ("all four inputs", "254 / 14"), ("at least ten per target", "238 / 9")]


def hits(col, N):
    per = N / len(T)
    tot = 0.0
    for t in T:
        s = C[C.target == t].copy()
        s["_s"] = col[s.index]
        s = s.sort_values("_s", ascending=False)
        k = min(len(s), per)
        lo = int(np.floor(k))
        tot += s.h.values[:lo].sum() + ((k - lo) * s.h.values[lo] if lo < len(s) else 0)
    return tot


fig = plt.figure(figsize=(9.4, 3.6))
ax = fig.add_axes([0.02, 0.05, 0.44, 0.86])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
for i, (label, count) in enumerate(STEPS):
    y = 88 - i * 11
    w = 72 - i * 2.5
    ax.add_patch(FancyBboxPatch((8, y - 3.4), w, 6.8, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#EAF1F8", ec="#4A4A4A", lw=0.7))
    ax.text(8 + w / 2, y + 1.0, label, ha="center", va="center", fontsize=8)
    ax.text(8 + w / 2, y - 1.8, count, ha="center", va="center", fontsize=7.5, color="#4A4A4A")
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((44, y - 3.8), (44, y - 7.0), arrowstyle="-|>",
                                     mutation_scale=7, lw=0.7, color="#4A4A4A"))
ax.set_title("a  Cohorts from the release to 238 designs", loc="left", fontsize=9)
ax2 = fig.add_axes([0.55, 0.14, 0.43, 0.72])
Ns = np.arange(1, 40)
ax2.plot(Ns, [hits(C.zf.values, N) for N in Ns], color="#D55E00", lw=1.8, label="composite")
ax2.plot(Ns, [hits(C.ipsae_mean.values, N) for N in Ns], color="#0072B2", lw=1.6, label="mean ipSAE")
ax2.set_xlabel("Total budget N (designs, split equally across targets)", fontsize=8)
ax2.set_ylabel("Expected head hits", fontsize=8)
ax2.set_title("b  Hits against total budget", loc="left", fontsize=9)
ax2.legend(fontsize=7, frameon=False)
ax2.tick_params(labelsize=7)
ax2.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure1.png"), dpi=600)
print("figure1.png written")
