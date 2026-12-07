# -*- coding: utf-8 -*-
"""Table 1 tie-averaged column, with every derived column built here."""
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
C["zf"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2
C["noCompact"] = (C.a + 0.5 * C.c) / 1.5
C["axisMean"] = (g.ipsae_mean.transform(lambda s: s.rank(pct=True)) + 0.5 * C.b + 0.5 * C.c) / 2


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(col):
    return round(float(np.mean([ap(f.h.values, f[col].values) for _, f in C.groupby("target") if f.h.sum() > 0])), 3)


def tie(col, draws=4000):
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(draws):
        C["_j"] = C[col].values + rng.normal(0, 1e-9, len(C))
        vals.append(np.mean([ap(f.h.values, f._j.values) for _, f in C.groupby("target") if f.h.sum() > 0]))
    return round(float(np.mean(vals)), 3)


for name, col in [("ZF-DRA", "zf"), ("single-score ipSAE reference", "sc_s_q25"),
                  ("mean ipSAE", "ipsae_mean"), ("interface RMSD (negated)", "sc_RMSD"),
                  ("without compactness", "noCompact"), ("first axis by mean ipSAE", "axisMean")]:
    print(f"{name:<30} single {macro(col):.3f}  tie-averaged {tie(col):.3f}")

S7 = pd.read_csv(os.path.join(HERE, "data", "TABLE_S7_released_pipeline_arms.csv"))
S10 = pd.read_csv(os.path.join(HERE, "data", "TABLE_S10b_delivered_order_by_design.csv"))
C["arm3"] = S7.arm3.values
C["rank_inv"] = S10.rank_pct_inv.values
for name, col in [("reconstructed three-arm", "arm3"), ("pooled campaign rank", "rank_inv")]:
    print(f"{name:<30} single {macro(col):.3f}  tie-averaged {tie(col, draws=1000):.3f}")
