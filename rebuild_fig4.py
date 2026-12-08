# -*- coding: utf-8 -*-
"""Regenerate Figure 4 (budget response, first vendor and the 178-design paired subset)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
W = pd.read_csv(os.path.join(HERE, "data", "TABLE_S17b_vendor2_paired_subset.csv"))
for df in (C, W):
    df["h"] = df.h.astype(float)
C["zf"] = C.sc_ZFDRA


def hits(df, col, N):
    T = sorted(df.target.unique())
    per = N / len(T)
    tot = 0.0
    for t in T:
        s = df[df.target == t].copy()
        s["_s"] = s[col].values
        s = s.sort_values("_s", ascending=False, kind="stable")
        k = min(len(s), per)
        lo = int(np.floor(k))
        tot += s.h.values[:lo].sum() + ((k - lo) * s.h.values[lo] if lo < len(s) else 0)
    return tot


Ns = np.arange(1, 46)
fig, ax = plt.subplots(figsize=(6.5, 2.8))
for df, style, tag in [(C, "-", "first vendor"), (W, "--", "178-design paired subset")]:
    ax.plot(Ns, [hits(df, "zf", N) for N in Ns], style, color="#D55E00", lw=1.6, label=f"composite, {tag}")
    ax.plot(Ns, [hits(df, "ipsae_mean", N) for N in Ns], style, color="#0072B2", lw=1.2, label=f"mean ipSAE, {tag}")
ax.set_xlabel("Total budget N (designs, split equally)", fontsize=7)
ax.set_ylabel("Expected head hits", fontsize=7)
ax.set_title("Hits against total budget, both cohorts", loc="left", fontsize=7.5)
ax.legend(fontsize=6, frameon=False, ncol=2)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure4.png"), dpi=600)
fig.savefig(os.path.join(HERE, "figure4.pdf"))
print("figure4.png written; N=9 first vendor:", round(hits(C, "zf", 9), 2),
      "| 178 subset:", round(hits(W, "zf", 9), 2))
