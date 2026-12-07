# -*- coding: utf-8 -*-
"""Rebuild Figure 5 with an unambiguous total-budget axis and a two-cohort threshold panel."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RES = r"F:\DSH_Galatea\Affinity_Intelligence\BINDERRANK_INDUSTRIAL_BENCHMARK\results"
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#4A4A4A"

c = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
c["h"] = c.h.astype(float)
T = sorted(c.target.unique())


def hits(col, N):
    per = N / len(T)
    tot = 0.0
    for t in T:
        s = c[c.target == t].copy()
        s["_s"] = col[s.index]
        s = s.sort_values("_s", ascending=False)
        k = min(len(s), per)
        lo = int(np.floor(k))
        frac = k - lo
        tot += s.h.values[:lo].sum()
        if lo < len(s):
            tot += frac * s.h.values[lo]
    return tot


fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4))

ax = axes[0]
N = np.arange(1, 61)
ax.plot(N, [hits(c.sc_ZFDRA.values, n) for n in N], color=ORANGE, lw=1.8, label="composite")
ax.plot(N, [hits(c.ipsae_mean.values, n) for n in N], color=BLUE, lw=1.8, label="mean ipSAE")
ax.plot(N, [hits(c.sc_s_q25.values, n) for n in N], color=GREY, lw=1.2, ls="--",
        label="incumbent q25")
ax.set_xlabel("Total budget N (designs, all nine targets)", fontsize=7.5)
ax.set_ylabel("Expected head hits", fontsize=7.5)
ax.set_title("a  Hits against total budget", loc="left", fontsize=8)
ax.legend(fontsize=6, frameon=False)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)

ax = axes[1]
f = os.path.join(RES, "ABSOLUTE_KD_THRESHOLD_RESULTS.csv")
t = pd.read_csv(f)
ORDER = ["100 pM", "1 nM", "10 nM", "100 nM"]
for cohort, colour, label in [("adaptyv_238", ORANGE, "first vendor"),
                              ("twist_strict", BLUE, "strict second vendor")]:
    sub = t[(t.cohort == cohort) & (t.budget == 20)]
    zf = sub[sub.method == "ZF-DRA"].groupby("threshold").hits.mean().reindex(ORDER)
    inc = sub[sub.method == "ipSAE q25"].groupby("threshold").hits.mean().reindex(ORDER)
    x = np.arange(len(ORDER))
    off = -0.18 if cohort == "adaptyv_238" else 0.18
    ax.plot(x + off, zf.values, "o-", color=colour, lw=1.6, ms=4, label=f"composite, {label}")
    ax.plot(x + off, inc.values, "s--", color=colour, lw=1.0, ms=3, alpha=0.6,
            label=f"incumbent, {label}")
ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels(ORDER, fontsize=6.5)
ax.set_xlabel("Affinity threshold", fontsize=7.5)
ax.set_ylabel("Expected hits at N = 20", fontsize=7.5)
ax.set_title("b  Thresholds, both cohorts", loc="left", fontsize=8)
ax.legend(fontsize=5.2, frameon=False)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
out = os.path.join(BASE, "Fig5_rebuilt")
fig.savefig(out + ".png", dpi=400)
fig.savefig(out + ".svg")
print("wrote", out)
print("hits at N=20:", round(hits(c.sc_ZFDRA.values, 20), 2), round(hits(c.ipsae_mean.values, 20), 2))
