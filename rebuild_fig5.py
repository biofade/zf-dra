# -*- coding: utf-8 -*-
"""Regenerate Figure 5 (first-vendor threshold comparison) from Table_S21."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
S = pd.read_csv(os.path.join(HERE, "data", "ABSOLUTE_KD_THRESHOLD_RESULTS.csv"))
order = ["100 pM", "1 nM", "10 nM", "100 nM"]
sub = S[(S.cohort == "adaptyv_238") & (S.budget == 20)]
delta = [sub[(sub.threshold == t) & (sub.method == "ZF-DRA")].hits.sum()
         - sub[(sub.threshold == t) & (sub.method == "ipSAE q25")].hits.sum() for t in order]

fig, ax = plt.subplots(figsize=(4.4, 3.0))
ax.plot(range(4), delta, "o-", color="#D55E00", lw=1.8, ms=4)
ax.axhline(0, color="#888888", lw=0.8)
ax.set_xticks(range(4))
ax.set_xticklabels(order, fontsize=6.8)
ax.set_xlabel("Affinity threshold (stricter to the left)", fontsize=7)
ax.set_ylabel("Hits, composite minus reference", fontsize=7)
ax.set_title("First vendor, k = 20 per target", loc="left", fontsize=8)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure5.png"), dpi=400)
print("figure5.png written; deltas:", delta)
