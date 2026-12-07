# -*- coding: utf-8 -*-
"""Rebuild Figure 3 from shipped data: budget ablation (a) and per-target Shapley (b)."""
import itertools
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#4A4A4A"
LIGHT = "#7FB3D5"

c = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
c["h"] = c.h.astype(float)
g = c.groupby("target")
c["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
c["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
c["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))

W = {"a": 0.5, "b": 0.25, "c": 0.25}
TARGETS = sorted(c.target.unique())


def score(subset):
    v = np.zeros(len(c))
    for k in subset:
        v = v + W[k] * c[k].values
    return v


def hits_at(col, N):
    per = N / len(TARGETS)
    total = 0.0
    for t in TARGETS:
        sub = c[c.target == t].copy()
        sub["_s"] = col[sub.index]
        sub = sub.sort_values("_s", ascending=False)
        k = min(len(sub), per)
        lo = int(np.floor(k))
        frac = k - lo
        total += sub.h.values[:lo].sum()
        if lo < len(sub):
            total += frac * sub.h.values[lo]
    return total


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


fig = plt.figure(figsize=(9.2, 7.2))
ax = fig.add_subplot(2, 1, 1)

curves = {
    "full (a+b+c)": {"a", "b", "c"},
    "without C": {"a", "b"},
    "without B": {"a", "c"},
    "without A": {"b", "c"},
    "A only": {"a"},
    "B only": {"b"},
    "C only": {"c"},
}
styles = [BLUE, LIGHT, ORANGE, GREEN, GREY, "#999999", "#B5651D"]
for (label, subset), colour in zip(curves.items(), styles):
    col = score(subset)
    n_vals = range(1, 40)
    ax.plot(list(n_vals), [hits_at(col, N) for N in n_vals], color=colour, lw=1.6, label=label)
ax.set_xlabel("Total budget N (designs, allocated in proportion to pool size)", fontsize=8)
ax.set_ylabel("Expected head hits", fontsize=8)
ax.set_title("a  Ablation across the experimental budget (N = 1\u201339)", loc="left", fontsize=9)
ax.legend(fontsize=6, frameon=False, ncol=2)
ax.tick_params(labelsize=7)
ax.spines[["top", "right"]].set_visible(False)

# ---- panel b: per-target Shapley on AUPRC
def value(frame, subset):
    v = np.zeros(len(frame))
    for k in subset:
        v = v + W[k] * frame[k].values
    return ap(frame.h.values, v)


players = ["a", "b", "c"]
rows = []
for t in TARGETS:
    f = c[c.target == t]
    if f.h.sum() < 1:
        continue
    phi = {}
    for p in players:
        tot = 0.0
        others = [q for q in players if q != p]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(len(S)) * math.factorial(len(players) - len(S) - 1) / math.factorial(len(players))
                tot += wgt * (value(f, list(S) + [p]) - value(f, list(S)))
        phi[p] = tot
    rows.append(dict(target=t, **phi))
S = pd.DataFrame(rows).sort_values("a", ascending=False)

ax2 = fig.add_subplot(2, 1, 2)
data = S[players].values
im = ax2.imshow(data, cmap="RdBu_r", vmin=-0.4, vmax=0.4, aspect="auto")
ax2.set_xticks(range(3))
ax2.set_xticklabels(["ipSAE t2b q25", "compactness", "contact recovery"], fontsize=7)
ax2.set_yticks(range(len(S)))
ax2.set_yticklabels(S.target, fontsize=7)
for i in range(len(S)):
    for j in range(3):
        v = data[i, j]
        ax2.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=6.4,
                 color="white" if abs(v) > 0.25 else "black")
ax2.set_title("b  Per-target Shapley attribution on AUPRC (primary cohort)", loc="left", fontsize=9)
cb = fig.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)
cb.set_label("\u0394AUPRC", fontsize=7)
cb.ax.tick_params(labelsize=6)

plt.tight_layout()
out = os.path.join(BASE, "Fig3_rebuilt")
fig.savefig(out + ".png", dpi=400)
fig.savefig(out + ".svg")
print("wrote", out)
print(S.round(2).to_string(index=False))
