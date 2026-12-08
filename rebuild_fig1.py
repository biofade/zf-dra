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
STEPS = [("released campaign", "1,440 / 16"), ("assayed", "1,333 / 15"), ("non-control", "1,308 / 15"),
         ("binding call", "1,242 / 15"), ("binding-positive", "337 / 14"), ("quantitative label", "308 / 14"),
         ("adaptyv head cohort", "238 / 9")]


def hits(col, N):
    per = N / len(T)
    tot = 0.0
    for t in T:
        s = C[C.target == t].copy()
        s["_s"] = col[s.index]
        s = s.sort_values("_s", ascending=False, kind="stable")
        k = min(len(s), per)
        lo = int(np.floor(k))
        tot += s.h.values[:lo].sum() + ((k - lo) * s.h.values[lo] if lo < len(s) else 0)
    return tot


fig = plt.figure(figsize=(6.5, 3.2))
ax = fig.add_axes([0.01, 0.02, 0.46, 0.88])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
for i, (label, count) in enumerate(STEPS):
    y = 94 - i * 11.6
    w = 76 - i * 2.6
    ax.add_patch(FancyBboxPatch((6, y - 4.6), w, 9.2, boxstyle="round,pad=0.3,rounding_size=1.2",
                                fc="#EAF1F8", ec="#4A4A4A", lw=0.7))
    ax.text(6 + w / 2, y + 1.9, label, ha="center", va="center", fontsize=7)
    ax.text(6 + w / 2, y - 2.1, count, ha="center", va="center", fontsize=6.5, color="#333333")
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((30, y - 4.9), (30, y - 6.6), arrowstyle="-|>",
                                     mutation_scale=5, lw=0.6, color="#4A4A4A"))
ax.set_title("a  Cohorts from the release to 238 designs", loc="left", fontsize=7.5)

ax2 = fig.add_axes([0.56, 0.18, 0.42, 0.70])
Ns = np.arange(1, 40)
ceil = [sum(min(N / len(T), f.h.sum()) for _, f in C.groupby("target")) for N in Ns]
ax2.plot(Ns, ceil, ":", color="#4A4A4A", lw=1.0, label="attainable ceiling")
ax2.plot(Ns, [hits(C.zf.values, N) for N in Ns], color="#D55E00", lw=1.8, label="composite")
ax2.plot(Ns, [hits(C.ipsae_mean.values, N) for N in Ns], color="#0072B2", lw=1.5, label="mean ipSAE")
ax2.set_xlabel("Total budget N (split equally)", fontsize=7)
ax2.set_ylabel("Expected head hits", fontsize=7)
ax2.set_title("b  Hits against total budget", loc="left", fontsize=7.5)
ax2.legend(fontsize=6.5, frameon=False)
ax2.tick_params(labelsize=6.5)
ax2.spines[["top", "right"]].set_visible(False)
fig.savefig(os.path.join(HERE, "figure1.png"), dpi=600)
fig.savefig(os.path.join(HERE, "figure1.pdf"))
print("figure1.png written")
