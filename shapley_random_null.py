# -*- coding: utf-8 -*-
"""Per-target Shapley attribution under the random-head null (Table S15)."""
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


def expected_random_ap(n, h):
    if h == 0:
        return 0.0
    tot = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            tot += (j / p) * math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
    return tot / h


rows = []
for t, f in C.groupby("target"):
    n, h = len(f), int(f.h.sum())
    if h < 1:
        continue
    v = {}
    for r in range(4):
        for subset in itertools.combinations("abc", r):
            if not subset:
                v[subset] = expected_random_ap(n, h)
            else:
                s = np.zeros(n)
                for k in subset:
                    s = s + (0.5 if k == "a" else 0.25) * f[k].values
                v[subset] = ap(f.h.values, s)
    phi = {}
    for pl in "abc":
        tot = 0.0
        others = [q for q in "abc" if q != pl]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                wgt = math.factorial(len(S)) * math.factorial(3 - len(S) - 1) / math.factorial(3)
                tot += wgt * (v[tuple(sorted(S + (pl,)))] - v[S])
        phi[pl] = tot
    rows.append(dict(target=t, a=phi["a"], b=phi["b"], c=phi["c"]))
T = pd.DataFrame(rows)
print(T.round(3).to_string(index=False))
print("column means:", T[["a", "b", "c"]].mean().round(3).to_dict())
