# -*- coding: utf-8 -*-
"""Head-rule sensitivity (Table S19)."""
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
C["zf"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2 - (0.25 + 0.25 / g.target.transform("size"))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(X, col):
    return round(float(np.mean([ap(f.h.values, f[col].values) for _, f in X.groupby("target") if f.h.sum() > 0])), 3)


for label, kind, val in [("top decile", "frac", 0.10), ("top 20%", "frac", 0.20), ("top 25%", "frac", 0.25),
                         ("fixed 2", "k", 2), ("fixed 4", "k", 4)]:
    X = C.copy()
    X["hh"] = 0.0
    for _, f in X.groupby("target"):
        kk = max(1, int(np.ceil(val * len(f)))) if kind == "frac" else min(val, len(f))
        X.loc[f.nlargest(kk, "pKd_adaptyv").index, "hh"] = 1.0
    X["h"] = X.hh
    print(f"{label:<10} heads {int(X.h.sum()):>3} composite {macro(X, 'zf'):.3f} "
          f"mean ipSAE {macro(X, 'ipsae_mean'):.3f} reference {macro(X, 'sc_s_q25'):.3f}")
