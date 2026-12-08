# -*- coding: utf-8 -*-
"""Paired comparisons on the second-vendor subset and on the provenance subset."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
C["h"] = C.h.astype(float)


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def paired(frame, a, b):
    d = []
    for t, f in frame.groupby("target"):
        if f.h.sum() == 0:
            continue
        d.append(ap(f.h.values, f[a].values) - ap(f.h.values, f[b].values))
    d = np.array(d)
    rng = np.random.default_rng(0)
    boots = [np.mean(rng.choice(d, len(d), replace=True)) for _ in range(1000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return len(d), float(d.mean()), (float(lo), float(hi)), int((d > 0).sum())


# ---------------------------------------------------------------- 178 subset
S17b = pd.read_csv(os.path.join(DATA, "TABLE_S17b_vendor2_paired_subset.csv"))
n, mean, (lo, hi), wins = paired(S17b, "zf", "ipsae_mean")
print(f"178 subset: {n} targets  mean {mean:+.3f}  CI {lo:+.3f} to {hi:+.3f}  wins {wins}/{n}")
for col in ("zf", "ipsae_mean"):
    print(f"  {col} macro AP {np.mean([ap(f.h.values, f[col].values) for _, f in S17b.groupby('target') if f.h.sum() > 0]):.3f}")

# ---------------------------------------------------------------- 231 provenance subset
S11 = pd.read_csv(os.path.join(DATA, "TABLE_S11_released_final_ranking_instruments.csv"))
M = C.merge(S11, on="full_name", how="inner").dropna(subset=["ipSAE_ptxv2", "sc_DockQ_ptxv2"])
M = M[M.target.isin(C[C.h == 1].target.unique())]
for col in ("ipSAE_ptxv2", "sc_DockQ_ptxv2"):
    M["r_" + col] = M.groupby("target")[col].transform(lambda s: s.rank(pct=True))
M["prov"] = (M.r_ipSAE_ptxv2 + M.r_sc_DockQ_ptxv2) / 2
print("\n231 subset: designs", len(M), "targets", M.target.nunique(), "heads", int(M.h.sum()))
for col in ("prov", "sc_ZFDRA", "sc_s_q25", "ipsae_mean"):
    print(f"  {col:<14} macro AP "
          f"{np.mean([ap(f.h.values, f[col].values) for _, f in M.groupby('target') if f.h.sum() > 0]):.3f}")
n, mean, (lo, hi), wins = paired(M, "sc_ZFDRA", "prov")
print(f"paired ZF-DRA - provenance: {n} targets mean {mean:+.3f} CI {lo:+.3f} to {hi:+.3f} wins {wins}/{n}")
d = np.array([ap(f.h.values, f.sc_ZFDRA.values) - ap(f.h.values, f.prov.values)
              for _, f in M.groupby("target") if f.h.sum() > 0])
obs = d.mean()
cnt = 0
for signs in np.ndindex(*([2] * len(d))):
    s = np.array([1 if x == 1 else -1 for x in signs])
    if abs((d * s).mean()) >= abs(obs) - 1e-12:
        cnt += 1
print("exact sign-flip p (two-sided):", round(cnt / 2 ** len(d), 4))
