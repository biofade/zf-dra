# -*- coding: utf-8 -*-
"""Detection endpoint: macro AP for ipSAE and the two-axis variant, with the permutation null."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = pd.read_csv(os.path.join(HERE, "data", "DETECTION_POOL_1242.csv")).dropna(subset=["ipsae_min", "t2b_q25", "fnat_min"])
g = P.groupby("target")
P["r_ip"] = g.ipsae_min.transform(lambda s: s.rank(pct=True))
P["r_t2b"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
P["r_fn"] = P.groupby("target").fnat_min.transform(lambda s: s.rank(pct=True))
P["two"] = (P.r_t2b + P.r_fn) / 2


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(col):
    return round(float(np.mean([ap(f.binding.values, f[col].values) for _, f in P.groupby("target")
                                if f.binding.sum() > 0])), 3)


print("designs", len(P), "targets", P.target.nunique(), "binders", int(P.binding.sum()))
print("ipSAE macro AP:", macro("r_ip"))
print("two-axis macro AP:", macro("two"))
rng = np.random.default_rng(0)
nulls = []
for _ in range(1000):
    d = P.copy()
    d["binding"] = d.groupby("target").binding.transform(lambda s: rng.permutation(s.values))
    nulls.append(np.mean([ap(f.binding.values, f["two"].values) for _, f in d.groupby("target")
                          if f.binding.sum() > 0]))
print("permutation null 95th percentile:", round(float(np.percentile(nulls, 95)), 3))

d = []
for t, f in P.groupby("target"):
    if f.binding.sum() > 0:
        d.append(ap(f.binding.values, f.r_ip.values) - ap(f.binding.values, f["two"].values))
d = np.array(d)
rng = np.random.default_rng(0)
boots = [np.mean(rng.choice(d, len(d))) for _ in range(2000)]
print("paired ipSAE minus two-axis: %+.3f [%.3f, %.3f] over %d targets" %
      (d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(d)))
