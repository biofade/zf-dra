# -*- coding: utf-8 -*-
"""Shapley attribution for every metric in Table S15 (AUPRC and Hits@1/5/10/20)."""
import itertools
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
g = C.groupby("target")
C["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def random_ap(n, h):
    if h == 0:
        return 0.0
    tot = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            tot += (j / p) * math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
    return tot / h


def value(subset, metric):
    vals = []
    for _, f in C.groupby("target"):
        n, h = len(f), int(f.h.sum())
        if h < 1:
            continue
        if metric == "AUPRC":
            if not subset:
                vals.append(random_ap(n, h))
            else:
                s = sum((0.5 if k == "a" else 0.25) * f[k].values for k in subset)
                vals.append(ap(f.h.values, s))
        else:
            k_top = int(metric.split("@")[1])
            if not subset:
                vals.append(min(k_top, n) * h / n)
            else:
                s = sum((0.5 if k == "a" else 0.25) * f[k].values for k in subset)
                vals.append(f.h.values[np.argsort(-s, kind="stable")[:k_top]].sum())
    return float(np.mean(vals))


rows = []
for metric in ["AUPRC", "Hits@1", "Hits@5", "Hits@10", "Hits@20"]:
    v = {}
    for r in range(4):
        for subset in itertools.combinations("abc", r):
            v[subset] = value(subset, metric)
    phi = {}
    for pl in "abc":
        tot = 0.0
        others = [q for q in "abc" if q != pl]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                w = math.factorial(len(S)) * math.factorial(3 - len(S) - 1) / math.factorial(3)
                tot += w * (v[tuple(sorted(S + (pl,)))] - v[S])
        phi[pl] = tot
    move = v[("a", "b", "c")] - v[()]
    rows.append(dict(metric=metric, v_empty=round(v[()], 4), v_full=round(v[("a", "b", "c")], 4),
                     total_move=round(move, 4), share_ipSAE=round(phi["a"] / move, 3),
                     share_compactness=round(phi["b"] / move, 3), share_recovery=round(phi["c"] / move, 3),
                     raw_ipSAE=round(phi["a"], 4), raw_compactness=round(phi["b"], 4),
                     raw_recovery=round(phi["c"], 4)))
T = pd.DataFrame(rows)
print(T.to_string(index=False))
T.to_csv(os.path.join(HERE, "data", "TABLE_S15_shapley_by_metric.csv"), index=False)
print("data/TABLE_S15_shapley_by_metric.csv written")
