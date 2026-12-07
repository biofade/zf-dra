# -*- coding: utf-8 -*-
"""Rebuild Figure 3 with a Shapley panel whose empty coalition is random head placement."""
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
BLUE, LIGHT, ORANGE, GREEN, GREY = "#0072B2", "#7FB3D5", "#D55E00", "#009E73", "#4A4A4A"

c = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
c["h"] = c.h.astype(float)
g = c.groupby("target")
c["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
c["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
c["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))
W = {"a": 0.5, "b": 0.25, "c": 0.25}
TARGETS = sorted(c.target.unique())


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def expected_random_ap(n, h):
    if h == 0:
        return 0.0
    total = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            total += (j / p) * math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
    return total / h


# ---- panel a: ablation curves
fig = plt.figure(figsize=(9.2, 6.6))
ax = fig.add_subplot(2, 1, 1)


def score(subset):
    v = np.zeros(len(c))
    for k in subset:
        v = v + W[k] * c[k].values
    return v


def hits(col, N):
    per = N / len(TARGETS)
    total = 0.0
    for t in TARGETS:
        s = c[c.target == t].copy()
        s["_s"] = col[s.index]
        s = s.sort_values("_s", ascending=False)
        k = min(len(s), per)
        lo = int(np.floor(k))
        total += s.h.values[:lo].sum()
        if lo < len(s):
            total += (k - lo) * s.h.values[lo]
    return total


CURVES = {"full (a+b+c)": {"a", "b", "c"}, "without C": {"a", "b"}, "without B": {"a", "c"},
          "without A": {"b", "c"}, "A only": {"a"}, "B only": {"b"}, "C only": {"c"}}
COLOURS = [BLUE, LIGHT, ORANGE, GREEN, GREY, "#999999", "#B5651D"]
for (label, subset), colour in zip(CURVES.items(), COLOURS):
    ax.plot(list(range(1, 40)), [hits(score(subset), N) for N in range(1, 40)],
            color=colour, lw=1.6, label=label)
ax.set_xlabel("Total budget N (designs, allocated in proportion to pool size)", fontsize=8)
ax.set_ylabel("Expected head hits", fontsize=8)
ax.set_title("a  Ablation across the experimental budget (N = 1\u201339)", loc="left", fontsize=9)
ax.legend(fontsize=6, frameon=False, ncol=2)
ax.tick_params(labelsize=7)
ax.spines[["top", "right"]].set_visible(False)

# ---- panel b: per-target Shapley with random-head empty coalition
rows = []
for t in TARGETS:
    f = c[c.target == t]
    n, h = len(f), int(f.h.sum())
    if h < 1:
        continue
    v = {}
    for r in range(4):
        for subset in itertools.combinations("abc", r):
            if not subset:
                v[subset] = expected_random_ap(n, h)
            else:
                sc = np.zeros(n)
                for k in subset:
                    sc = sc + W[k] * f[k].values
                v[subset] = ap(f.h.values, sc)
    phi = {}
    for p in "abc":
        tot = 0.0
        others = [q for q in "abc" if q != p]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(len(S)) * math.factorial(3 - len(S) - 1) / math.factorial(3)
                tot += wgt * (v[tuple(sorted(S + (p,)))] - v[S])
        phi[p] = tot
    rows.append(dict(target=t, a=phi["a"], b=phi["b"], c=phi["c"]))
S = pd.DataFrame(rows).sort_values("a", ascending=False)

ax2 = fig.add_subplot(2, 1, 2)
data = S[["a", "b", "c"]].values
im = ax2.imshow(data, cmap="RdBu_r", vmin=-0.45, vmax=0.45, aspect="auto")
ax2.set_xticks(range(3))
ax2.set_xticklabels(["ipSAE t2b q25", "compactness", "contact recovery"], fontsize=7)
ax2.set_yticks(range(len(S)))
ax2.set_yticklabels(S.target, fontsize=7)
for i in range(len(S)):
    for j in range(3):
        val = data[i, j]
        ax2.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=6.6,
                 color="white" if abs(val) > 0.28 else "black")
ax2.set_title("b  Per-target Shapley on AUPRC, empty coalition = random head placement", loc="left", fontsize=9)
cb = fig.colorbar(im, ax=ax2, fraction=0.03, pad=0.02)
cb.set_label("\u0394AUPRC", fontsize=7)
cb.ax.tick_params(labelsize=6)

plt.tight_layout()
fig.savefig(os.path.join(BASE, "Fig3_rebuilt.png"), dpi=400)
fig.savefig(os.path.join(BASE, "Fig3_rebuilt.svg"))
print(S.round(3).to_string(index=False))
print("row sums equal full-minus-empty by construction")
