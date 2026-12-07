# -*- coding: utf-8 -*-
"""Regenerate Figure 6 (per-target average precision heat map)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


rows = []
for t, f in C.groupby("target"):
    if f.h.sum() == 0:
        continue
    rows.append(dict(target=t, composite=ap(f.h.values, f.sc_ZFDRA.values),
                     mean_ipSAE=ap(f.h.values, f.ipsae_mean.values)))
T = pd.DataFrame(rows)
T["delta"] = T.composite - T.mean_ipSAE
T = T.sort_values("delta", ascending=False)
fig, ax = plt.subplots(figsize=(5.2, 4.4))
data = T[["composite", "mean_ipSAE", "delta"]].values
im = ax.imshow(data, cmap="RdBu_r", vmin=-0.5, vmax=0.5, aspect="auto")
ax.set_xticks(range(3))
ax.set_xticklabels(["composite", "mean ipSAE", "delta"], fontsize=8)
ax.set_yticks(range(len(T)))
ax.set_yticklabels(T.target, fontsize=8)
for i in range(len(T)):
    for j in range(3):
        ax.text(j, i, f"{data[i, j]:+.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(data[i, j]) > 0.3 else "black")
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
cb.set_label("AP", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure6.png"), dpi=600)
print("figure6.png written")
