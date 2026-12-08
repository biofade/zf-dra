# -*- coding: utf-8 -*-
"""Figure 6: per-target AP and the difference, on separate colour scales."""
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

fig, axes = plt.subplots(1, 2, figsize=(6.6, 5.7),
                         gridspec_kw={"width_ratios": [2, 1]})
left = T[["composite", "mean_ipSAE"]].values
im1 = axes[0].imshow(left, cmap="Blues", vmin=0.0, vmax=1.0, aspect="auto")
axes[0].set_title("a  within-target AP", loc="left", fontsize=7.5, fontweight="bold")
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["composite", "mean ipSAE"], fontsize=7)
axes[0].set_yticks(range(len(T)))
axes[0].set_yticklabels(T.target, fontsize=7)
for i in range(len(T)):
    for j in range(2):
        axes[0].text(j, i, f"{left[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                     color="white" if left[i, j] > 0.55 else "black")
cb1 = fig.colorbar(im1, ax=axes[0], fraction=0.05, pad=0.03)
cb1.set_label("AP", fontsize=7)
cb1.ax.tick_params(labelsize=6)

d = T.delta.values.reshape(-1, 1)
im2 = axes[1].imshow(d, cmap="RdBu_r", vmin=-0.8, vmax=0.8, aspect="auto")
axes[1].set_title("b  paired difference", loc="left", fontsize=7.5, fontweight="bold")
axes[1].set_xticks([0])
axes[1].set_xticklabels(["ΔAP"], fontsize=7)
axes[1].set_yticks(range(len(T)))
axes[1].set_yticklabels([])
for i in range(len(T)):
    axes[1].text(0, i, f"{d[i, 0]:+.2f}", ha="center", va="center", fontsize=6.5,
                 color="white" if abs(d[i, 0]) > 0.45 else "black")
cb2 = fig.colorbar(im2, ax=axes[1], fraction=0.09, pad=0.05)
cb2.set_label("ΔAP", fontsize=7)
cb2.ax.tick_params(labelsize=6)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure6.png"), dpi=600)
fig.savefig(os.path.join(HERE, "figure6.pdf"))
print("figure6.png written")
