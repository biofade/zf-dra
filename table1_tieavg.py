# -*- coding: utf-8 -*-
"""Table 1 columns that need tie handling or record-derived baselines."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(col):
    return round(float(np.mean([ap(f.h.values, f[col].values) for _, f in C.groupby("target") if f.h.sum() > 0])), 3)


def tie_averaged(col, draws=4000):
    rng = np.random.default_rng(0)
    vals = []
    for _ in range(draws):
        C["_j"] = C[col].values + rng.normal(0, 1e-9, len(C))
        vals.append(np.mean([ap(f.h.values, f._j.values) for _, f in C.groupby("target") if f.h.sum() > 0]))
    return round(float(np.mean(vals)), 3)


for col in ["sc_ZFDRA", "ipsae_mean", "sc_s_q25", "sc_RMSD", "sc_noCompact", "sc_axisMean"]:
    print(f"{col:<10} single {macro(col):.3f}  tie-averaged {tie_averaged(col):.3f}")
print("three-arm reconstruction", macro("sc_arm3") if "sc_arm3" in C.columns else "see Table S7")
print("delivered order", macro("rank_pct_inv") if "rank_pct_inv" in C.columns else "see Table S10b")
