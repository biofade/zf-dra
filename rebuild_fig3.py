# -*- coding: utf-8 -*-
"""Figure 3: component ablation on the primary cohort (a) and across the
experimental budget (b)."""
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
C["noRecovery"] = (C.a + 0.5 * C.b) / 1.5
C["noCompact"] = (C.a + 0.5 * C.c) / 1.5
C["noFirst"] = 0.5 * C.b + 0.5 * C.c
C["onlyA"], C["onlyB"], C["onlyC"] = C.a, C.b, C.c
T = sorted(C.target.unique())


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(col):
    return float(np.mean([ap(f.h.values, f[col].values) for _, f in C.groupby("target")
                          if f.h.sum() > 0]))


def curve(col, Ns):
    out = []
    for N in Ns:
        per = N / len(T)
        tot = 0.0
        for t in T:
            s = C[C.target == t].copy()
            s["_s"] = C.loc[s.index, col].values
            s = s.sort_values("_s", ascending=False, kind="stable")
            k = min(len(s), per)
            lo = int(np.floor(k))
            tot += s.h.values[:lo].sum() + ((k - lo) * s.h.values[lo] if lo < len(s) else 0)
        out.append(tot)
    return out


fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(6.6, 3.25),
                               gridspec_kw={"width_ratios": [1.0, 1.15]})

bars = [("full", "full"), ("noRecovery", "w/o recovery"), ("noCompact", "w/o compactness"),
        ("noFirst", "w/o ipSAE axis"), ("onlyA", "ipSAE only"),
        ("onlyB", "compactness only"), ("onlyC", "recovery only")]
vals = [macro(c) for c, _ in bars]
cols = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#56B4E9", "#7F7F7F", "#E69F00"]
ax0.bar(range(len(vals)), vals, color=cols, width=0.68)
for i, v in enumerate(vals):
    ax0.text(i, v + 0.015, f"{v:.3f}", ha="center", fontsize=5.8)
ax0.set_xticks(range(len(bars)))
ax0.set_xticklabels([b[1] for b in bars], fontsize=5.6, rotation=38, ha="right",
                    rotation_mode="anchor")
ax0.set_ylabel("Macro average precision", fontsize=7)
ax0.set_ylim(0, 0.70)
ax0.tick_params(labelsize=6)
ax0.spines[["top", "right"]].set_visible(False)
ax0.set_title("a  Component ablation on the primary cohort", loc="left", fontsize=7.5,
              fontweight="bold")

Ns = np.arange(1, 40)
series = [
    ("full", "full (a+b+c)", "#D55E00", "-", 1.8),
    ("noRecovery", "without the third term", "#0072B2", (0, (4, 1.2)), 1.3),
    ("noCompact", "without compactness", "#009E73", (0, (6, 1.2, 1.2, 1.2)), 1.3),
    ("noFirst", "without the first axis", "#CC79A7", (0, (1, 1)), 1.5),
    ("onlyA", "first axis only", "#56B4E9", (0, (5, 1.2, 1, 1.2)), 1.3),
    ("onlyB", "compactness only", "#7F7F7F", (0, (3, 1)), 1.3),
    ("onlyC", "third term only", "#E69F00", (0, (1, 1.2, 4, 1.2)), 1.3),
]
for col, lab, colour, style, lw in series:
    ax1.plot(Ns, curve(col, Ns), color=colour, lw=lw, ls=style, label=lab)
ax1.legend(fontsize=4.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="0.8",
           ncol=2, loc="lower right", handlelength=1.8, columnspacing=0.7, borderpad=0.3,
           labelspacing=0.25)
ax1.set_xlabel("Total budget N (designs, split equally across the nine targets)", fontsize=7)
ax1.set_ylabel("Expected head hits", fontsize=7)
ax1.tick_params(labelsize=6)
ax1.spines[["top", "right"]].set_visible(False)
ax1.set_title("b  Ablation across the budget (N = 1\u201339)", loc="left",
              fontsize=7.5, fontweight="bold")

plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure3.png"), dpi=600)
fig.savefig(os.path.join(HERE, "figure3.pdf"))
print("figure3.png written; bar values:", [round(v, 3) for v in vals])
