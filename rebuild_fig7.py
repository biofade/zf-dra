# -*- coding: utf-8 -*-
"""Regenerate Figure 7 (evaluation folds, length terciles and the two tasks)."""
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


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(df, col):
    return float(np.mean([ap(f.h.values, f[col].values) for _, f in df.groupby("target") if f.h.sum() > 0]))


MULTI = ["Latent GDF-8", "Nipah-G", "VEGF-A"]
folds = [("first vendor", macro(C, "sc_ZFDRA"), macro(C, "ipsae_mean")),
         ("second vendor", macro(W, "zf"), macro(W, "ipsae_mean")),
         ("monomeric", macro(C[~C.target.isin(MULTI)], "sc_ZFDRA"), macro(C[~C.target.isin(MULTI)], "ipsae_mean")),
         ("multimeric", macro(C[C.target.isin(MULTI)], "sc_ZFDRA"), macro(C[C.target.isin(MULTI)], "ipsae_mean"))]
C["tercile"] = pd.qcut(C.binder_length, 3, labels=["short", "middle", "long"])
terc = [(str(k), macro(g, "sc_ZFDRA"), macro(g, "binder_length")) for k, g in C.groupby("tercile", observed=True)]

fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
x = np.arange(len(folds))
axes[0].bar(x - 0.19, [f[1] for f in folds], 0.36, color="#D55E00", label="composite")
axes[0].bar(x + 0.19, [f[2] for f in folds], 0.36, color="#0072B2", label="mean ipSAE")
axes[0].set_xticks(x)
axes[0].set_xticklabels([f[0] for f in folds], fontsize=8)
axes[0].set_ylabel("Macro average precision", fontsize=8)
axes[0].set_title("a  evaluation folds", loc="left", fontsize=9)
axes[0].legend(fontsize=7, frameon=False)
axes[0].tick_params(labelsize=7)
axes[0].spines[["top", "right"]].set_visible(False)
xx = np.arange(len(terc))
axes[1].bar(xx - 0.19, [t[1] for t in terc], 0.36, color="#D55E00", label="composite")
axes[1].bar(xx + 0.19, [t[2] for t in terc], 0.36, color="#4A4A4A", label="length only")
axes[1].set_xticks(xx)
axes[1].set_xticklabels([t[0] for t in terc], fontsize=8)
axes[1].set_ylabel("Macro average precision", fontsize=8)
axes[1].set_title("b  binder-length terciles", loc="left", fontsize=9)
axes[1].legend(fontsize=7, frameon=False)
axes[1].tick_params(labelsize=7)
axes[1].spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure7.png"), dpi=600)
print("figure7.png written")
