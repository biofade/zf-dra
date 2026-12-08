# -*- coding: utf-8 -*-
"""Table S2: percentile bootstrap intervals over targets (1,000 resamples, seed 0)."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
g = C.groupby("target")
C["r_t2b"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["zf"] = C.sc_ZFDRA

GROUPS = [f for _, f in C.groupby("target") if f.h.sum() > 0]


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(col):
    return float(np.mean([ap(f.h.values, f[col].values) for f in GROUPS]))


def ci(col, draws=1000):
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(draws):
        idx = rng.integers(0, len(GROUPS), len(GROUPS))
        vals.append(np.mean([ap(GROUPS[i].h.values, GROUPS[i][col].values) for i in idx]))
    return np.percentile(vals, [2.5, 97.5])


rows = []
for name, col in [("ZF-DRA", "zf"), ("t2b_q25 (first axis)", "r_t2b")]:
    lo, hi = ci(col)
    rows.append(dict(score=name, AP=round(macro(col), 3), CI_low=round(float(lo), 3),
                     CI_high=round(float(hi), 3)))
    print(f"{name:<26} AP {macro(col):.3f}  95% CI {lo:.3f}-{hi:.3f}")

pd.DataFrame(rows).to_csv(os.path.join(HERE, "data", "TABLE_S2_bootstrap_CI.csv"), index=False)
print("TABLE_S2_bootstrap_CI.csv written")
