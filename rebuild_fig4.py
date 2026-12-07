# -*- coding: utf-8 -*-
"""Rebuild Figure 4 from the two cohorts so it cannot disagree with the ablation table."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#4A4A4A"

C = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
G = C.groupby("target")
C["a"] = G.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = G.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = G.fnat_min.transform(lambda s: s.rank(pct=True))
C["zf"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2

W = pd.read_csv(os.path.join(D, "TABLE_S17_second_vendor_scores.csv"))
GW = W.groupby("target")
W["a"] = GW.t2b_q25.transform(lambda s: s.rank(pct=True))
W["b"] = GW.support_contacts.transform(lambda s: (-s).rank(pct=True))
W["c"] = GW.fnat_min.transform(lambda s: s.rank(pct=True))
W["zf"] = (W.a + 0.5 * W.b + 0.5 * W.c) / 2
W["sc_s_q25"] = W.s_q25
W["ipsae_mean"] = W.ipsae_mean


def curve(frame, col, Ns):
    targets = sorted(frame.target.unique())
    out = []
    for N in Ns:
        per = N / len(targets)
        tot = 0.0
        for t in targets:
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


Ns = np.arange(1, 46)
fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3))
for frame, style, label in [(C, "-", "first vendor"), (W, "--", "second vendor, strict")]:
    axes[0].plot(Ns, curve(frame, "zf", Ns), style, color=ORANGE, lw=1.7, label=f"composite, {label}")
    axes[0].plot(Ns, curve(frame, "ipsae_mean", Ns), style, color=BLUE, lw=1.4, label=f"mean ipSAE, {label}")
    axes[0].plot(Ns, curve(frame, "sc_s_q25", Ns), style, color=GREY, lw=1.1, label=f"incumbent q25, {label}")

axes[0].set_xlabel("Total budget N (designs, all targets)", fontsize=7.5)
axes[0].set_ylabel("Expected head hits", fontsize=7.5)
axes[0].set_title("a  Hits against total budget", loc="left", fontsize=8)
axes[0].legend(fontsize=5.0, frameon=False, ncol=2)
axes[0].tick_params(labelsize=6.5)
axes[0].spines[["top", "right"]].set_visible(False)

for frame, style, label in [(C, "-", "first vendor"), (W, "--", "second vendor, strict")]:
    hits = curve(frame, "zf", Ns)
    targets = frame.target.nunique()
    rate = hits / Ns
    axes[1].plot(Ns, rate, style, color=ORANGE, lw=1.7, label=f"composite, {label}")
axes[1].set_xlabel("Total budget N (designs, all targets)", fontsize=7.5)
axes[1].set_ylabel("Hit rate (hits per design assayed)", fontsize=7.5)
axes[1].set_title("b  Hit rate against total budget", loc="left", fontsize=8)
axes[1].legend(fontsize=5.2, frameon=False)
axes[1].tick_params(labelsize=6.5)
axes[1].spines[["top", "right"]].set_visible(False)

plt.tight_layout()
fig.savefig(os.path.join(BASE, "Fig4_rebuilt.png"), dpi=400)
fig.savefig(os.path.join(BASE, "Fig4_rebuilt.svg"))
print("hits at N=9/18/27 (first vendor):", [round(v, 2) for v in curve(C, "zf", np.array([9, 18, 27]))])
print("hits at N=9/18/27 (second vendor):", [round(v, 2) for v in curve(W, "zf", np.array([9, 18, 27]))])
