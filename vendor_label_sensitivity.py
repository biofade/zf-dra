# -*- coding: utf-8 -*-
"""Table S25: headline metrics under the vendor fit and under the released refit.

The released label pKd_adaptyv is -log10 of the standardized 1:1 refit. Some
readers may prefer the vendor's own fit (kd_M); this script recomputes head
labels and the headline metrics under that alternative label.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
S = pd.read_csv(os.path.join(DATA, "TABLE_S25b_vendor_label_per_design.csv"))
C = C.merge(S[["uuid", "pKd_vendor", "head_vendor"]], on="uuid", how="left")


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(frame, label, score):
    return round(float(np.mean([ap(f[label].values, f[score].values)
                                for _, f in frame.groupby("target") if f[label].sum() > 0])), 3)


def firsts(frame, label, score):
    return int(sum(int(f.loc[f[score].idxmax(), label]) for _, f in frame.groupby("target")))


V = C.dropna(subset=["head_vendor"]).copy()
V["hv"] = V["head_vendor"].astype(float)
print("designs with a vendor fit:", len(V), "of", len(C))
print("head labels changed:", int((V.h != V.hv).sum()), "| released heads retained:",
      int(((V.h == 1) & (V.hv == 1)).sum()), "of", int(V.h.sum()))
rows = [("designs with this label", len(C), len(V)),
        ("composite macro AP", macro(C, "h", "sc_ZFDRA"), macro(V, "hv", "sc_ZFDRA")),
        ("mean ipSAE macro AP", macro(C, "h", "ipsae_mean"), macro(V, "hv", "ipsae_mean")),
        ("ipSAE q25 macro AP", macro(C, "h", "sc_s_q25"), macro(V, "hv", "sc_s_q25")),
        ("first-place heads", firsts(C, "h", "sc_ZFDRA"), firsts(V, "hv", "sc_ZFDRA"))]
print(pd.DataFrame(rows, columns=["metric", "released refit", "vendor fit"]).to_string(index=False))
