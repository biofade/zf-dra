# -*- coding: utf-8 -*-
"""Shapley with the empty coalition defined as random head placement, and the efficiency check."""
import itertools
import math
import os

import numpy as np
import pandas as pd

D = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\SUBMISSION_PACKAGE\04_code_and_data\data"
c = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
c["h"] = c.h.astype(float)
g = c.groupby("target")
c["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
c["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
c["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))
W = {"a": 0.5, "b": 0.25, "c": 0.25}


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def expected_random_ap(n, h):
    """Expected AP when the h heads are placed uniformly at random among n designs."""
    if h == 0:
        return 0.0
    total = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            prob = math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
            total += (j / p) * prob
    return total / h


rows = []
for t, f in c.groupby("target"):
    n, h = len(f), int(f.h.sum())
    if h < 1:
        continue
    v = {}
    for r in range(4):
        for subset in itertools.combinations("abc", r):
            if not subset:
                v[subset] = expected_random_ap(n, h)
                continue
            score = np.zeros(len(f))
            for k in subset:
                score = score + W[k] * f[k].values
            v[subset] = ap(f.h.values, score)
    phi = {}
    for p in "abc":
        tot = 0.0
        others = [q for q in "abc" if q != p]
        for r in range(len(others) + 1):
            for S in itertools.combinations(others, r):
                wgt = (math.factorial(len(S)) * math.factorial(3 - len(S) - 1)
                       / math.factorial(3))
                tot += wgt * (v[tuple(sorted(S + (p,)))] - v[S])
        phi[p] = tot
    rows.append(dict(target=t, n=n, h=h, empty=v[()], full=v[("a", "b", "c")],
                     sum_phi=sum(phi.values()), a=phi["a"], b=phi["b"], c=phi["c"]))

T = pd.DataFrame(rows).sort_values("a", ascending=False)
T["gap"] = T.sum_phi - (T.full - T.empty)
print(T.round(3).to_string(index=False))
print("\nmax |efficiency gap|:", round(float(T.gap.abs().max()), 6))
print("column means: a %.3f b %.3f c %.3f" % (T.a.mean(), T.b.mean(), T.c.mean()))
T.to_csv(r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\shapley_check.csv", index=False)
