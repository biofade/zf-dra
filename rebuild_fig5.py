# -*- coding: utf-8 -*-
"""Figure 5: hits among the top twenty at four affinity thresholds, both methods."""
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
C["r_t2b"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["r_rim"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["r_fn"] = g.fnat_min.transform(lambda s: s.rank(pct=True))
C["zf"] = (C.r_t2b + 0.5 * C.r_rim + 0.5 * C.r_fn) / 2
C["ref"] = g.ipsae_mean.transform(lambda s: s.rank(pct=True))

order = [("100 pM", 10.0), ("1 nM", 9.0), ("10 nM", 8.0), ("100 nM", 7.0)]
zf, rf = [], []
for _, pk in order:
    tot = {"zf": 0, "ref": 0}
    for t, f in C.groupby("target"):
        k = min(20, len(f))
        for col in ("zf", "ref"):
            o = np.argsort(-f[col].values, kind="stable")[:k]
            tot[col] += int((f.pKd_adaptyv.values[o] >= pk).sum())
    zf.append(tot["zf"])
    rf.append(tot["ref"])
print("hits", zf, rf)

x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.bar(x - 0.19, zf, 0.36, color="#D55E00", label="composite")
ax.bar(x + 0.19, rf, 0.36, color="#0072B2", label="ipSAE reference")
for i, (a, b) in enumerate(zip(zf, rf)):
    ax.text(i - 0.19, a + 1.2, str(a), ha="center", fontsize=6.5)
    ax.text(i + 0.19, b + 1.2, str(b), ha="center", fontsize=6.5)
ax.set_xticks(x)
ax.set_xticklabels([k for k, _ in order], fontsize=7)
ax.set_xlabel("Affinity threshold (stricter to the left)", fontsize=7)
ax.set_ylabel("Measured heads in the top 20", fontsize=7)
ax.set_title("First vendor, k = 20 per target", loc="left", fontsize=8)
ax.legend(fontsize=6.5, frameon=False)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure5.png"), dpi=400)
print("figure5.png written")
