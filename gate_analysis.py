# -*- coding: utf-8 -*-
"""Two-stage gate analysis behind the gating paragraph.

Reports the three routes on the pool that all three can be scored on, the exact
random-ordering expectation of average precision, the fill-last sensitivity, and
the fraction of binders and heads retained by three gate rules.
"""
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

G = pd.read_csv(os.path.join(DATA, "TABLE_S4_gated_pool.csv"))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def expected_ap(n, h):
    """Exact E[AP] of a uniformly random ordering (finite population)."""
    if h == 0:
        return np.nan
    total = 0.0
    for i in range(1, h + 1):
        e = 0.0
        for p in range(i, n - h + i + 1):
            e += math.comb(p - 1, i - 1) * math.comb(n - p, h - i) / math.comb(n, h) / p
        total += i * e
    return total / h


def routes(frame, label):
    print(f"\n{label}: {len(frame)} designs, {frame.target.nunique()} targets")
    for col in ("ipsae_mean", "ZF_DRA_score"):
        aps, first, n = [], 0, 0
        for t, f in frame.groupby("target"):
            if f.is_head.sum() == 0:
                continue
            s = f[col].values
            aps.append(ap(f.is_head.values, s))
            first += int(f.is_head.values[np.argsort(-s, kind="stable")[0]])
            n += 1
        print(f"  {col:<20} macro AP {np.mean(aps):.4f}  first {first}/{n} ({first/n:.3f})")
    exp = np.mean([expected_ap(len(f), int(f.is_head.sum())) for _, f in frame.groupby("target")
                   if f.is_head.sum() > 0])
    print(f"  random-ordering expectation {exp:.4f}")


routes(G, "gated pool, all nine targets")

# gate rules on the detection pool
D = pd.read_csv(os.path.join(DATA, "TABLE_S20_detection_pool.csv"))
C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
heads = set(C.loc[C.h == 1, "full_name"])
D["r"] = D.groupby("target").ipsae_min.transform(lambda s: s.rank(pct=True))
print("\ngate retention (1,242-design pool, 337 binders, 27 heads):")
for label, mask in [("absolute ipSAE >= 0.70", D.ipsae_min >= 0.70),
                    ("within-target top 50%", D.r > 0.5),
                    ("within-target top 30%", D.r > 0.7)]:
    keep = set(D.loc[mask, "full_name"])
    nb = int(D[D.full_name.isin(keep)].binding.sum())
    nh = len(heads & keep)
    print(f"  {label:<24} designs {len(keep):>4}  binders {nb}/337 = {nb/337:.3f}  "
          f"heads {nh}/27 = {nh/27:.3f}")
