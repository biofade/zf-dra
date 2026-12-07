# -*- coding: utf-8 -*-
"""Regenerate Figure 3 (component ablation across the budget, single panel)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
g = C.groupby("target")
C["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))
C["full"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2
C["noThird"] = (C.a + 0.5 * C.b)
C["noCompact"] = (C.a + 0.5 * C.c)
C["noFirst"] = (0.5 * C.b + 0.5 * C.c)
C["onlyA"], C["onlyB"], C["onlyC"] = C.a, C.b, C.c
T = sorted(C.target.unique())


def curve(col, Ns):
    out = []
    for N in Ns:
        per = N / len(T)
        tot = 0.0
        for t in T:
            s = C[C.target == t].copy()
            s["_s"] = C.loc[s.index, col].values
            s = s.sort_values("_s", ascending=False)
            k = min(len(s), per)
            lo = int(np.floor(k))
            tot += s.h.values[:lo].sum() + ((k - lo) * s.h.values[lo] if lo < len(s) else 0)
        out.append(tot)
    return out


Ns = np.arange(1, 40)
fig, ax = plt.subplots(figsize=(6.4, 3.4))
for col, lab, colour in [("full", "full (a+b+c)", "#D55E00"), ("noThird", "without the third term", "#8FBEDC"),
                         ("noCompact", "without compactness", "#4A4A4A"),
                         ("noFirst", "without the first axis", "#009E73"),
                         ("onlyA", "first axis only", "#4A4A4A"), ("onlyB", "compactness only", "#B0B0B0"),
                         ("onlyC", "third term only", "#B5651D")]:
    ax.plot(Ns, curve(col, Ns), color=colour, lw=1.5, label=lab)
ax.set_xlabel("Total budget N (designs, split equally across the nine targets)", fontsize=7.5)
ax.set_ylabel("Expected head hits", fontsize=7.5)
ax.set_title("Ablation across the experimental budget (N = 1-39)", loc="left", fontsize=8.5)
ax.legend(fontsize=6, frameon=False, ncol=2)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure3.png"), dpi=400)
print("figure3.png written")
