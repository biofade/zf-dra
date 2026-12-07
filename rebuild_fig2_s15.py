# -*- coding: utf-8 -*-
"""Regenerate Figure 2 (component ablation, single panel)."""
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
bars = [("full", (C.a + 0.5 * C.b + 0.5 * C.c) / 2), ("without\nrecovery", (C.a + 0.5 * C.b) / 1.5),
        ("without\ncompactness", (C.a + 0.5 * C.c) / 1.5), ("without\nipSAE axis", 0.5 * C.b + 0.5 * C.c),
        ("ipSAE axis\nonly", C.a), ("compactness\nonly", C.b), ("recovery\nonly", C.c)]


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


vals = []
for _, v in bars:
    C["_s"] = v.values
    vals.append(round(float(np.mean([ap(f.h.values, f._s.values) for _, f in C.groupby("target")
                                     if f.h.sum() > 0])), 3))
fig, ax = plt.subplots(figsize=(6.6, 3.0))
ax.bar(range(len(vals)), vals, color=["#D55E00", "#0072B2", "#009E73", "#4A4A4A", "#7FB3D5", "#A6A6A6", "#B5651D"],
       width=0.68)
for i, v in enumerate(vals):
    ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=6.5)
ax.set_xticks(range(len(bars)))
ax.set_xticklabels([b[0] for b in bars], fontsize=6.2)
ax.set_ylabel("Macro average precision", fontsize=7.5)
ax.set_ylim(0, 0.68)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Component ablation, primary cohort (238 designs, nine targets)", loc="left", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure2.png"), dpi=400)
print("figure2.png written; values:", vals)
