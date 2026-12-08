# -*- coding: utf-8 -*-
"""Sanity checks for the score definition and the evaluation cohort."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
targets = sorted(C.target.unique())
print("designs", len(C), "targets", len(targets), "heads", int(C.h.sum()))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


print("composite macro AP", round(float(np.mean([ap(f.h.values, f.sc_ZFDRA.values) for _, f in C.groupby("target")
                                                 if f.h.sum() > 0])), 4))
print("mean ipSAE macro AP", round(float(np.mean([ap(f.h.values, f.ipsae_mean.values) for _, f in C.groupby("target")
                                                    if f.h.sum() > 0])), 4))
