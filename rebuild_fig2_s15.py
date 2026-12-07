# -*- coding: utf-8 -*-
"""Rebuild Figure 2 as a single ablation panel and write the corrected Shapley table."""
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
SUP = os.path.join(BASE, "SUBMISSION_PACKAGE", "03_supplementary")
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#4A4A4A"

c = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
c["h"] = c.h.astype(float)
g = c.groupby("target")
c["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
c["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
c["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(col):
    return float(np.mean([ap(f.h.values, f[col].values) for _, f in c.groupby("target") if f.h.sum() > 0]))


BARS = [
    ("full", (c.a + 0.5 * c.b + 0.5 * c.c) / 2, ORANGE),
    ("without\nrecovery", (c.a + 0.5 * c.b) / 1.5, BLUE),
    ("without\ncompactness", (c.a + 0.5 * c.c) / 1.5, GREEN),
    ("without\nipSAE axis", (0.5 * c.b + 0.5 * c.c), GREY),
    ("ipSAE axis\nonly", c.a, "#7FB3D5"),
    ("compactness\nonly", c.b, "#A6A6A6"),
    ("recovery\nonly", c.c, "#B5651D"),
]
fig, ax = plt.subplots(figsize=(6.6, 3.0))
vals = []
for i, (label, score, colour) in enumerate(BARS):
    c["_s"] = score
    v = macro("_s")
    vals.append(v)
    ax.bar(i, v, color=colour, width=0.68)
    ax.text(i, v + 0.012, f"{v:.3f}", ha="center", fontsize=6.5)
ax.set_xticks(range(len(BARS)))
ax.set_xticklabels([b[0] for b in BARS], fontsize=6.2)
ax.set_ylabel("Macro average precision", fontsize=7.5)
ax.set_ylim(0, 0.68)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("Component ablation, primary cohort (238 designs, nine targets)", loc="left", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "Fig2_rebuilt.png"), dpi=400)
fig.savefig(os.path.join(BASE, "Fig2_rebuilt.svg"))
print("panel a values:", [round(v, 3) for v in vals])

# ---- Shapley with random-head empty coalition, expressed as shares of the total move
def expected_random_ap(n, h):
    if h == 0:
        return 0.0
    tot = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            tot += (j / p) * math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
    return tot / h


def metric_value(subset, metric):
    vals = []
    for t, f in c.groupby("target"):
        n, h = len(f), int(f.h.sum())
        if h < 1:
            continue
        if metric == "AUPRC":
            if not subset:
                vals.append(expected_random_ap(n, h))
            else:
                s = np.zeros(n)
                for k in subset:
                    s = s + (0.5 if k == "a" else 0.25) * f[k].values
                vals.append(ap(f.h.values, s))
        else:
            k_top = int(metric.split("@")[1])
            if not subset:
                vals.append(min(k_top, n) * h / n)
            else:
                s = np.zeros(n)
                for k in subset:
                    s = s + (0.5 if k == "a" else 0.25) * f[k].values
                order = np.argsort(-s, kind="stable")[:k_top]
                vals.append(f.h.values[order].sum())
    return float(np.mean(vals))


import itertools

rows = []
for metric in ["AUPRC", "Hits@1", "Hits@5", "Hits@10", "Hits@20"]:
    v = {}
    for r in range(4):
        for subset in itertools.combinations("abc", r):
            v[subset] = metric_value(subset, metric)
    phi = {}
    for pl in "abc":
        tot = 0.0
        others = [q for q in "abc" if q != pl]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(len(S)) * math.factorial(3 - len(S) - 1) / math.factorial(3)
                tot += wgt * (v[tuple(sorted(S + (pl,)))] - v[S])
        phi[pl] = tot
    total = v[("a", "b", "c")] - v[()]
    rows.append(dict(metric=metric, v_empty=round(v[()], 4), v_full=round(v[("a", "b", "c")], 4),
                     total_move=round(total, 4),
                     share_ipSAE=round(phi["a"] / total, 3), share_compactness=round(phi["b"] / total, 3),
                     share_recovery=round(phi["c"] / total, 3),
                     raw_ipSAE=round(phi["a"], 4), raw_compactness=round(phi["b"], 4),
                     raw_recovery=round(phi["c"], 4)))
T = pd.DataFrame(rows)
print(T.to_string(index=False))
T.to_csv(os.path.join(SUP, "Table_S15_shapley_by_metric.csv"), index=False)
pd.DataFrame(T).to_csv(os.path.join(D, "TABLE_S15_shapley_by_metric.csv"), index=False)
