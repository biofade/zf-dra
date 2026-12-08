# -*- coding: utf-8 -*-
"""Regenerate Figure 7 (folds, length terciles and the two tasks)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
W = pd.read_csv(os.path.join(HERE, "data", "TABLE_S17b_vendor2_paired_subset.csv"))
L = pd.read_csv(os.path.join(HERE, "data", "physicochem_features.csv"), usecols=["full_name", "binder_length"])
C = C.merge(L, on="full_name", how="left")
C["h"] = C.h.astype(float)
W["h"] = W.h.astype(float)
W["zf"] = (W.r_t2b + 0.5 * W.r_rim + 0.5 * W.r_fn) / 2 if {"r_t2b", "r_rim", "r_fn"} <= set(W.columns) else W.zf


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(df, col):
    return float(np.mean([ap(f.h.values, f[col].values) for _, f in df.groupby("target") if f.h.sum() > 0]))



# detection endpoint, computed from the archived pool
Pd = pd.read_csv(os.path.join(HERE, "data", "DETECTION_POOL_1242.csv")).dropna(
    subset=["ipsae_min", "t2b_q25", "fnat_min"])
gd = Pd.groupby("target")
Pd["r_ip"] = gd.ipsae_min.transform(lambda s: s.rank(pct=True))
Pd["r_t2b"] = gd.t2b_q25.transform(lambda s: s.rank(pct=True))
Pd["r_fn"] = gd.fnat_min.transform(lambda s: s.rank(pct=True))
Pd["two"] = (Pd.r_t2b + Pd.r_fn) / 2


def dmacro(col):
    return float(np.mean([ap(f.binding.values, f[col].values) for _, f in Pd.groupby("target")
                          if f.binding.sum() > 0]))


rng = np.random.default_rng(0)
nulls = []
for _ in range(1000):
    q = Pd.copy()
    q["binding"] = q.groupby("target").binding.transform(lambda s: rng.permutation(s.values))
    nulls.append(float(np.mean([ap(f.binding.values, f["two"].values) for _, f in q.groupby("target")
                                if f.binding.sum() > 0])))
DET_NULL = round(float(np.percentile(nulls, 95)), 3)

MULTI = ["Latent GDF-8", "Nipah-G", "VEGF-A"]
folds = [("first vendor", macro(C, "sc_ZFDRA"), macro(C, "ipsae_mean")),
         ("second vendor", macro(W, "zf"), macro(W, "ipsae_mean")),
         ("non-multimeric", macro(C[~C.target.isin(MULTI)], "sc_ZFDRA"), macro(C[~C.target.isin(MULTI)], "ipsae_mean")),
         ("multimeric", macro(C[C.target.isin(MULTI)], "sc_ZFDRA"), macro(C[C.target.isin(MULTI)], "ipsae_mean"))]
C["tercile"] = pd.qcut(C.binder_length, 3, labels=["short", "middle", "long"])
terc = [(str(k), macro(g, "sc_ZFDRA"), macro(g, "binder_length")) for k, g in C.groupby("tercile", observed=True)]
tasks = [("ipSAE (detection)", round(dmacro("r_ip"), 3)), ("two-axis (detection)", round(dmacro("two"), 3)), ("ipSAE (screening)", macro(C, "ipsae_mean")), ("three-axis (screening)", macro(C, "sc_ZFDRA"))]

fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6))
x = np.arange(len(folds))
axes[0].bar(x - 0.19, [f[1] for f in folds], 0.36, color="#D55E00", label="composite")
axes[0].bar(x + 0.19, [f[2] for f in folds], 0.36, color="#0072B2", label="mean ipSAE")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f[0] for f in folds], fontsize=5.5, rotation=20)
axes[0].set_title("a  evaluation settings", loc="left", fontsize=7)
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
axes[2].plot([-0.42, 0.95], [DET_NULL, DET_NULL], color="#4A4A4A", ls=":", lw=0.8)
axes[2].text(1.10, DET_NULL - 0.006, f"null {DET_NULL:.3f}", ha="center", va="top", fontsize=4.6,
             color="#4A4A4A", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"))
axes[2].set_xticks(pos)
axes[2].set_xticklabels([t[0] for t in tasks], fontsize=5.2, rotation=20)
axes[2].set_ylim(0, 0.68)
axes[2].set_title("c  the two tasks", loc="left", fontsize=7)
axes[2].set_ylabel("Macro average precision", fontsize=6.5)
axes[2].tick_params(labelsize=5.5)
axes[2].spines[["top", "right"]].set_visible(False)
plt.subplots_adjust(bottom=0.28, wspace=0.45)
fig.savefig(os.path.join(HERE, "figure5.png"), dpi=400)
print("figure5.png written:", [round(v, 3) for _, v in tasks])
