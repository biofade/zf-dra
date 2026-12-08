# -*- coding: utf-8 -*-
"""Exact paired sign-flip tests against the four baselines, with the Holm correction.

The two-instrument provenance baseline is paired on its own 231-design subset
(Table S11); the other three use the full 238-design cohort.
"""
import itertools
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
S10 = pd.read_csv(os.path.join(DATA, "TABLE_S10b_delivered_order_by_design.csv"))
C = C.merge(S10[["full_name", "rank_pct_inv"]], on="full_name", how="left")
S11 = pd.read_csv(os.path.join(DATA, "TABLE_S11_released_final_ranking_instruments.csv"))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def per_target(frame, col):
    return np.array([ap(f.h.values, f[col].values) for _, f in frame.groupby("target")
                     if f.h.sum() > 0 and f[col].notna().all()])


def exact_p(d):
    obs = d.mean()
    cnt = tot = 0
    for signs in itertools.product([-1, 1], repeat=len(d)):
        tot += 1
        if abs((d * np.array(signs)).mean()) >= abs(obs) - 1e-12:
            cnt += 1
    return cnt / tot, obs


base = per_target(C, "sc_ZFDRA")
rows = []
for name, col in [("single-score ipSAE reference", "sc_s_q25"), ("mean ipSAE", "ipsae_mean"),
                  ("delivered order", "rank_pct_inv")]:
    d = base - per_target(C, col)
    p, obs = exact_p(d)
    rows.append(dict(baseline=name, mean=round(float(obs), 4), p_exact=round(p, 4),
                     wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum())))

# provenance baseline: equal-weight rank average of the two released instruments
M = C.merge(S11, on="full_name", how="inner").dropna(subset=["ipSAE_ptxv2", "sc_DockQ_ptxv2"])
for col in ("ipSAE_ptxv2", "sc_DockQ_ptxv2"):
    M["r_" + col] = M.groupby("target")[col].transform(lambda s: s.rank(pct=True))
M["prov"] = (M.r_ipSAE_ptxv2 + M.r_sc_DockQ_ptxv2) / 2
d = per_target(M, "sc_ZFDRA") - per_target(M, "prov")
p, obs = exact_p(d)
rows.append(dict(baseline="provenance two-instrument (231 designs)", mean=round(float(obs), 4),
                 p_exact=round(p, 4), wins=int((d > 0).sum()), ties=int((d == 0).sum()),
                 losses=int((d < 0).sum())))

T = pd.DataFrame(rows).sort_values("p_exact").reset_index(drop=True)
k = len(T)
holm, prev = [], 0.0
for i in range(k):
    prev = max(prev, (k - i) * T.p_exact[i])
    holm.append(round(min(1.0, prev), 4))
T["p_holm"] = holm
print(T.to_string(index=False))
print("Holm family of", k, "baselines")
