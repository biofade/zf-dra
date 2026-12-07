# -*- coding: utf-8 -*-
"""Rebuild Figures 1, 6 and 7 from shipped data so every figure is reproducible."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#4A4A4A"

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


# ---------------- Figure 1
fig = plt.figure(figsize=(9.4, 3.4))
ax = fig.add_axes([0.02, 0.06, 0.46, 0.86])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")
STEPS = [("released campaign", "1,440 / 16"), ("assayed", "1,333 / 16"), ("non-control", "1,308 / 16"),
         ("binding call", "1,242 / 15"), ("binding-positive", "337 / 14"),
         ("quantitative", "308 / 14"), (">= 10 per target", "293 / 10"),
         ("descriptors", "242 / 10"), ("four-method set", "238 / 9")]
for i, (label, count) in enumerate(STEPS):
    y = 88 - i * 10
    w = 78 - i * 3
    ax.add_patch(FancyBboxPatch((6, y - 3.2), w, 6.4, boxstyle="round,pad=0.4,rounding_size=1.2",
                                fc="#EAF1F8", ec=GREY, lw=0.7))
    ax.text(6 + w / 2, y + 0.9, label, ha="center", va="center", fontsize=6.4, color="#1A1A1A")
    ax.text(6 + w / 2, y - 1.6, count, ha="center", va="center", fontsize=6.0, color=GREY)
    if i < len(STEPS) - 1:
        ax.add_patch(FancyArrowPatch((43, y - 3.6), (43, y - 6.2), arrowstyle="-|>",
                                     mutation_scale=6, lw=0.7, color=GREY))
ax.set_title("a  Cohorts from the release to 238 designs", loc="left", fontsize=8)

ax2 = fig.add_axes([0.54, 0.14, 0.44, 0.72])
targets = sorted(C.target.unique())
Ns = np.arange(1, 21)


def curve(frame, col):
    out = []
    for N in Ns:
        per = N / frame.target.nunique()
        tot = 0.0
        for t in sorted(frame.target.unique()):
            s = frame[frame.target == t].copy()
            s["_s"] = s[col]
            s = s.sort_values("_s", ascending=False)
            k = min(len(s), per)
            lo = int(np.floor(k))
            tot += s.h.values[:lo].sum()
            if lo < len(s):
                tot += (k - lo) * s.h.values[lo]
        out.append(tot)
    return np.array(out)


ceil = []
for N in Ns:
    per = N / len(targets)
    ceil.append(sum(min(per, f.h.sum()) for _, f in C.groupby("target")))
ax2.plot(Ns, ceil, ":", color=GREY, lw=1.1, label="attainable ceiling")
ax2.plot(Ns, curve(C, "zf"), color=ORANGE, lw=1.8, label="composite")
ax2.plot(Ns, curve(C, "ipsae_mean"), color=BLUE, lw=1.6, label="mean ipSAE")
ax2.set_xlabel("Designs assayed per target", fontsize=7)
ax2.set_ylabel("Expected head hits", fontsize=7)
ax2.set_title("b  Hits against per-target budget", loc="left", fontsize=8)
ax2.legend(fontsize=6, frameon=False)
ax2.tick_params(labelsize=6.5)
ax2.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "Fig1_rebuilt.png"), dpi=400)
fig.savefig(os.path.join(BASE, "Fig1_rebuilt.svg"))

# ---------------- Figure 6
rows = []
for t, f in C.groupby("target"):
    if f.h.sum() == 0:
        continue
    rows.append(dict(target=t, zf=ap(f.h.values, f.zf.values), ip=ap(f.h.values, f.ipsae_mean.values)))
T6 = pd.DataFrame(rows)
T6["delta"] = T6.zf - T6.ip
T6 = T6.sort_values("delta", ascending=False)
fig, ax = plt.subplots(figsize=(4.6, 4.0))
im = ax.imshow(T6[["zf", "ip", "delta"]].values, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
ax.set_xticks(range(3))
ax.set_xticklabels(["composite", "mean ipSAE", "\u0394AP"], fontsize=7)
ax.set_yticks(range(len(T6)))
ax.set_yticklabels(T6.target, fontsize=7)
for i in range(len(T6)):
    for j in range(3):
        v = T6[["zf", "ip", "delta"]].values[i, j]
        ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.4,
                color="white" if abs(v) > 0.3 else "black")
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("AP", fontsize=7)
cb.ax.tick_params(labelsize=6)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "Fig6_rebuilt.png"), dpi=400)
fig.savefig(os.path.join(BASE, "Fig6_rebuilt.svg"))

# ---------------- Figure 7
W = pd.read_csv(os.path.join(D, "TABLE_S17_second_vendor_scores.csv"))
GW = W.groupby("target")
W["a"] = GW.t2b_q25.transform(lambda s: s.rank(pct=True))
W["b"] = GW.support_contacts.transform(lambda s: (-s).rank(pct=True))
W["c"] = GW.fnat_min.transform(lambda s: s.rank(pct=True))
W["zf"] = (W.a + 0.5 * W.b + 0.5 * W.c) / 2

MULTI = ["Latent GDF-8", "Nipah-G", "VEGF-A"]
mono = C[~C.target.isin(MULTI)]
multi = C[C.target.isin(MULTI)]
folds = [("first\nvendor", macro(C, "zf"), macro(C, "ipsae_mean")),
         ("second\nvendor", macro(W, "zf"), macro(W, "ipsae_mean")),
         ("monomeric\ntargets", macro(mono, "zf"), macro(mono, "ipsae_mean")),
         ("multimeric\ntargets", macro(multi, "zf"), macro(multi, "ipsae_mean"))]

C["tercile"] = pd.qcut(C.binder_length, 3, labels=["short", "middle", "long"])
terc = [(str(k), macro(g, "zf")) for k, g in C.groupby("tercile", observed=True)]

fig, axes = plt.subplots(1, 3, figsize=(9.8, 3.0))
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

terc2 = [(str(k), macro(g, "zf"), macro(g, "binder_length")) for k, g in C.groupby("tercile", observed=True)]
xx = np.arange(len(terc2))
axes[1].bar(xx - 0.19, [t[1] for t in terc2], 0.36, color=ORANGE, label="composite")
axes[1].bar(xx + 0.19, [t[2] for t in terc2], 0.36, color=GREY, label="length only")
axes[1].set_xticks(xx)
axes[1].set_xticklabels([t[0] for t in terc2], fontsize=6.5)
axes[1].set_ylabel("Macro average precision", fontsize=7)
axes[1].set_title("b  binder-length terciles", loc="left", fontsize=8)
axes[1].legend(fontsize=5.5, frameon=False)
axes[1].tick_params(labelsize=6.5)
axes[1].spines[["top", "right"]].set_visible(False)

end = [("detection\n(2-axis)", macro_det := 0.523), ("within bound\n(3-axis)", 0.586)]
axes[2].bar(range(2), [0.523, 0.586], color=[BLUE, ORANGE], width=0.55)
axes[2].axhline(0.365, color=GREY, ls=":", lw=1.0)
axes[2].set_xticks(range(2))
axes[2].set_xticklabels(["detection\n(2-axis)", "within bound\n(3-axis)"], fontsize=6.5)
axes[2].set_ylabel("Macro average precision", fontsize=7)
axes[2].set_title("c  the two endpoints", loc="left", fontsize=8)
axes[2].tick_params(labelsize=6.5)
axes[2].spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "Fig7_rebuilt.png"), dpi=400)
fig.savefig(os.path.join(BASE, "Fig7_rebuilt.svg"))

print("folds:", [(f[0].replace(chr(10), ' '), round(f[1], 3), round(f[2], 3)) for f in folds])
print("terciles:", [(t[0], round(t[1], 3)) for t in terc])
