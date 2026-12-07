# -*- coding: utf-8 -*-
"""Rebuild Figure 7 with the two-task panel."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#4A4A4A"

C = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
G = C.groupby("target")
C["a"] = G.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = G.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = G.fnat_min.transform(lambda s: s.rank(pct=True))
C["zf"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2
LEN = pd.read_csv(r"D:\AffinityIntelligence2\02_datasets\raw\anthropic_full\data\tables\design_summary.csv",
                  usecols=["full_name", "binder_length"])
C = C.merge(LEN, on="full_name", how="left")


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(frame, col):
    return float(np.mean([ap(f.h.values, f[col].values) for _, f in frame.groupby("target") if f.h.sum() > 0]))


W = pd.read_csv(os.path.join(D, "TABLE_S17b_vendor2_paired_subset.csv"))
GW = W.groupby("target")
W["a"] = W.a
W["b"] = W.b
W["c"] = W.c
W["zf"] = W.zf

MULTI = ["Latent GDF-8", "Nipah-G", "VEGF-A"]
mono = C[~C.target.isin(MULTI)]
multi = C[C.target.isin(MULTI)]
folds = [("first\nvendor", macro(C, "zf"), macro(C, "ipsae_mean")),
         ("second\nvendor", macro(W, "zf"), macro(W, "ipsae_mean")),
         ("monomeric\ntargets", macro(mono, "zf"), macro(mono, "ipsae_mean")),
         ("multimeric\ntargets", macro(multi, "zf"), macro(multi, "ipsae_mean"))]

C["tercile"] = pd.qcut(C.binder_length, 3, labels=["short", "middle", "long"])
terc = [(str(k), macro(g, "zf"), macro(g, "binder_length")) for k, g in C.groupby("tercile", observed=True)]

fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.1))
x = np.arange(len(folds))
axes[0].bar(x - 0.19, [f[1] for f in folds], 0.36, color=ORANGE, label="composite")
axes[0].bar(x + 0.19, [f[2] for f in folds], 0.36, color=BLUE, label="mean ipSAE")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f[0] for f in folds], fontsize=6)
axes[0].set_ylabel("Macro average precision", fontsize=7)
axes[0].set_title("a  evaluation folds", loc="left", fontsize=8)
axes[0].legend(fontsize=5.5, frameon=False)
axes[0].tick_params(labelsize=6.5)
axes[0].spines[["top", "right"]].set_visible(False)

xx = np.arange(len(terc))
axes[1].bar(xx - 0.19, [t[1] for t in terc], 0.36, color=ORANGE, label="composite")
axes[1].bar(xx + 0.19, [t[2] for t in terc], 0.36, color=GREY, label="length only")
axes[1].set_xticks(xx)
axes[1].set_xticklabels([t[0] for t in terc], fontsize=6.5)
axes[1].set_ylabel("Macro average precision", fontsize=7)
axes[1].set_title("b  binder-length terciles", loc="left", fontsize=8)
axes[1].legend(fontsize=5.5, frameon=False)
axes[1].tick_params(labelsize=6.5)
axes[1].spines[["top", "right"]].set_visible(False)

pos = [0.0, 0.55, 1.65, 2.20]
vals = [0.523, 0.460, 0.445, 0.586]
cols = [BLUE, "#8FBEDC", BLUE, ORANGE]
axes[2].bar(pos, vals, 0.48, color=cols)
for p, v in zip(pos, vals):
    axes[2].text(p, v + 0.012, f"{v:.3f}", ha="center", fontsize=6.2)
axes[2].plot([-0.3, 0.85], [0.365, 0.365], color=GREY, ls=":", lw=1.0)
axes[2].text(-0.28, 0.377, "null 0.365", fontsize=5.4, color=GREY)
axes[2].set_xticks(pos)
axes[2].set_xticklabels(["ipSAE", "two-axis", "ipSAE", "three-axis"], fontsize=6.4)
axes[2].text(0.27, -0.085, "detection, 1,242 designs", ha="center", fontsize=5.8, transform=axes[2].transData)
axes[2].text(1.92, -0.085, "within bound, 238 designs", ha="center", fontsize=5.8, transform=axes[2].transData)
axes[2].set_ylim(0, 0.68)
axes[2].set_ylabel("Macro average precision", fontsize=7)
axes[2].set_title("c  the two tasks, each with its own construction", loc="left", fontsize=8)
axes[2].tick_params(labelsize=6.5)
axes[2].spines[["top", "right"]].set_visible(False)
plt.subplots_adjust(bottom=0.24)
fig.savefig(os.path.join(BASE, "Fig7_rebuilt.png"), dpi=400)
fig.savefig(os.path.join(BASE, "Fig7_rebuilt.svg"))
print("folds:", [(f[0].replace(chr(10), " "), round(f[1], 3), round(f[2], 3)) for f in folds])
print("terciles:", [(t[0], round(t[1], 3), round(t[2], 3)) for t in terc])
