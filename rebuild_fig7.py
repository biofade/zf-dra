# -*- coding: utf-8 -*-
"""Figure 7: measured positives in the top twenty at four affinity thresholds,
composite against the single-score ipSAE reference, from the threshold scan."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
A = pd.read_csv(os.path.join(HERE, "data", "ABSOLUTE_KD_THRESHOLD_RESULTS.csv"))
A = A[(A.cohort == "adaptyv_238") & (A.budget == 20)]

order = [("100 pM", "100 pM"), ("1 nM", "1 nM"), ("10 nM", "10 nM"), ("100 nM", "100 nM")]
zf, rf = [], []
for label, key in order:
    zf.append(int(A[(A.threshold == key) & (A.method == "ZF-DRA")].hits.sum()))
    rf.append(int(A[(A.threshold == key) & (A.method == "ipSAE q25")].hits.sum()))
print("hits", zf, rf, "differences", [a - b for a, b in zip(zf, rf)])

x = np.arange(len(order))
fig, ax = plt.subplots(figsize=(4.6, 3.0))
ax.bar(x - 0.19, zf, 0.36, color="#D55E00", label="composite")
ax.bar(x + 0.19, rf, 0.36, color="#0072B2", label="ipSAE q25 reference")
for i, (a, b) in enumerate(zip(zf, rf)):
    ax.text(i - 0.19, a + 1.2, str(a), ha="center", fontsize=6.5)
    ax.text(i + 0.19, b + 1.2, str(b), ha="center", fontsize=6.5)
    ax.text(i, max(a, b) + 5.0, f"+{a - b}", ha="center", fontsize=6.5, color="0.3")
ax.set_xticks(x)
ax.set_xticklabels([k for k, _ in order], fontsize=7)
ax.set_xlabel("Affinity threshold (stricter to the left)", fontsize=7)
ax.set_ylabel("Measured positives among the top 20 per target", fontsize=7)
ax.set_title("First vendor, k = 20 per target", loc="left", fontsize=8)
ax.legend(fontsize=6.5, frameon=False)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure7.png"), dpi=600)
fig.savefig(os.path.join(HERE, "figure7.pdf"))
print("figure7.png written")
