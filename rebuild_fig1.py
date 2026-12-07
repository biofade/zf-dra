# -*- coding: utf-8 -*-
"""R15: redraw Figures 1, 4 and 7 at 16.5 cm with legible lettering, then swap them in."""
import io
import os
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER"
PKG = os.path.join(BASE, "SUBMISSION_PACKAGE")
D = os.path.join(PKG, "04_code_and_data", "data")
CODE = os.path.join(PKG, "04_code_and_data")
MAN = os.path.join(PKG, "01_manuscript", "ZF-DRA_Manuscript.docx")

C = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
g = C.groupby("target")
C["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))
C["zf"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2
T = sorted(C.target.unique())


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


# ---------------- Figure 1
fig = plt.figure(figsize=(6.5, 3.0))
ax = fig.add_axes([0.02, 0.05, 0.44, 0.84])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
STEPS = [("released campaign", "1,440 / 16"), ("assayed", "1,333 / 16"), ("non-control", "1,308 / 16"),
         ("binding call", "1,242 / 15"), ("binding-positive", "337 / 14"), ("quantitative label", "308 / 14"),
         ("all four inputs", "254 / 14"), ("at least ten per target", "238 / 9")]
for i, (label, count) in enumerate(STEPS):
    y = 88 - i * 11
    w = 72 - i * 2.5
    ax.add_patch(FancyBboxPatch((8, y - 3.4), w, 6.8, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#EAF1F8", ec="#4A4A4A", lw=0.7))
    ax.text(8 + w / 2, y + 1.0, label, ha="center", va="center", fontsize=7)
    ax.text(8 + w / 2, y - 1.8, count, ha="center", va="center", fontsize=6.5, color="#4A4A4A")
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((44, y - 3.8), (44, y - 7.0), arrowstyle="-|>",
                                     mutation_scale=6, lw=0.7, color="#4A4A4A"))
ax.set_title("a  Cohorts from the release to 238 designs", loc="left", fontsize=7.5)

ax2 = fig.add_axes([0.55, 0.18, 0.43, 0.70])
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
fig.savefig(os.path.join(BASE, "Fig1_v3.png"), dpi=400)

# ---------------- Figure 7 (three panels)
W = pd.read_csv(os.path.join(D, "TABLE_S17b_vendor2_paired_subset.csv"))
W["h"] = W.h.astype(float)
L = pd.read_csv(os.path.join(D, "physicochem_features.csv"), usecols=["full_name", "binder_length"])
C2 = C.merge(L, on="full_name", how="left")


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(df, col):
    return float(np.mean([ap(f.h.values, f[col].values) for _, f in df.groupby("target") if f.h.sum() > 0]))


MULTI = ["Latent GDF-8", "Nipah-G", "VEGF-A"]
folds = [("first vendor", macro(C, "zf"), macro(C, "ipsae_mean")),
         ("second vendor", macro(W, "zf"), macro(W, "ipsae_mean")),
         ("monomeric", macro(C[~C.target.isin(MULTI)], "zf"), macro(C[~C.target.isin(MULTI)], "ipsae_mean")),
         ("multimeric", macro(C[C.target.isin(MULTI)], "zf"), macro(C[C.target.isin(MULTI)], "ipsae_mean"))]
C2["tercile"] = pd.qcut(C2.binder_length, 3, labels=["short", "middle", "long"])
terc = [(str(k), macro(gg, "zf"), macro(gg, "binder_length")) for k, gg in C2.groupby("tercile", observed=True)]
tasks = [("ipSAE", 0.523), ("two-axis", 0.460), ("ipSAE", 0.445), ("three-axis", 0.586)]

fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
x = np.arange(len(folds))
axes[0].bar(x - 0.19, [f[1] for f in folds], 0.36, color="#D55E00", label="composite")
axes[0].bar(x + 0.19, [f[2] for f in folds], 0.36, color="#0072B2", label="mean ipSAE")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f[0] for f in folds], fontsize=5.5, rotation=20)
axes[0].set_title("a  folds", loc="left", fontsize=7)
axes[0].set_ylabel("Macro average precision", fontsize=6.5)
axes[0].legend(fontsize=5.5, frameon=False)
axes[0].tick_params(labelsize=5.5)
axes[0].spines[["top", "right"]].set_visible(False)

xx = np.arange(len(terc))
axes[1].bar(xx - 0.19, [t[1] for t in terc], 0.36, color="#D55E00", label="composite")
axes[1].bar(xx + 0.19, [t[2] for t in terc], 0.36, color="#4A4A4A", label="length only")
axes[1].set_xticks(xx)
axes[1].set_xticklabels([t[0] for t in terc], fontsize=5.5)
axes[1].set_title("b  length terciles", loc="left", fontsize=7)
axes[1].set_ylabel("Macro average precision", fontsize=6.5)
axes[1].legend(fontsize=5.5, frameon=False)
axes[1].tick_params(labelsize=5.5)
axes[1].spines[["top", "right"]].set_visible(False)

pos = [0.0, 0.55, 1.65, 2.20]
cols = ["#0072B2", "#8FBEDC", "#0072B2", "#D55E00"]
axes[2].bar(pos, [v for _, v in tasks], 0.48, color=cols)
for pp, (_, v) in zip(pos, tasks):
    axes[2].text(pp, v + 0.012, f"{v:.3f}", ha="center", fontsize=5)
axes[2].axhline(0.365, color="#4A4A4A", ls=":", lw=0.8)
axes[2].set_xticks(pos)
axes[2].set_xticklabels([t[0] for t in tasks], fontsize=5.2, rotation=20)
axes[2].set_ylim(0, 0.68)
axes[2].set_title("c  the two tasks", loc="left", fontsize=7)
axes[2].set_ylabel("Macro average precision", fontsize=6.5)
axes[2].tick_params(labelsize=5.5)
axes[2].spines[["top", "right"]].set_visible(False)
plt.subplots_adjust(bottom=0.28, wspace=0.45)
fig.savefig(os.path.join(BASE, "Fig7_v4.png"), dpi=400)
print("figures redrawn: Fig1_v3.png, Fig7_v4.png")

# ---------------- swap into the manuscript
swap = {"word/media/image12.png": os.path.join(BASE, "Fig1_v3.png"),
        "word/media/image13.png": os.path.join(BASE, "Fig7_v4.png")}
tmp = MAN + ".tmp"
with zipfile.ZipFile(MAN) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for it in zin.infolist():
        src = swap.get(it.filename)
        zout.writestr(it, open(src, "rb").read() if src else zin.read(it.filename))
shutil.move(tmp, MAN)
print("Figure 1 and Figure 7 swapped")
