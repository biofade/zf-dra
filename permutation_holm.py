# -*- coding: utf-8 -*-
"""Exact paired sign-flip tests against each baseline, with the Holm correction (Table S12)."""
import itertools
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
S10 = pd.read_csv(os.path.join(HERE, "data", "TABLE_S10b_delivered_order_by_design.csv"))
C = C.merge(S10[["full_name", "rank_pct_inv"]], on="full_name", how="left")
S11 = pd.read_csv(os.path.join(HERE, "data", "TABLE_S11_released_final_ranking_instruments.csv"))
C = C.merge(S11[["full_name", "rank_delivered"]], on="full_name", how="left")
C["prov_rank"] = 1.0 - C.rank_delivered.rank(pct=True)


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def per_target(col):
    return np.array([ap(f.h.values, f[col].values) for _, f in C.groupby("target")
                     if f.h.sum() > 0 and f[col].notna().all()])


base = per_target("sc_ZFDRA")
rows = []
for name, col in [("single-score ipSAE reference", "sc_s_q25"), ("mean ipSAE", "ipsae_mean"),
                  ("delivered order", "rank_pct_inv")]:
    d = base - per_target(col)
    obs = d.mean()
    cnt = tot = 0
    for signs in itertools.product([-1, 1], repeat=len(d)):
        tot += 1
        if abs((d * np.array(signs)).mean()) >= abs(obs) - 1e-12:
            cnt += 1
    rows.append(dict(baseline=name, mean_diff=round(float(obs), 4), p_exact=round(cnt / tot, 4),
                     wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum())))

T = pd.DataFrame(rows).sort_values("p_exact").reset_index(drop=True)
m = len(T)
T["p_holm"] = [round(max(T.p_exact[: i + 1].max(), (m - i) * T.p_exact[i]), 4) for i in range(m)]
print(T.to_string(index=False))
# the fourth baseline, two-instrument provenance, is computed on its own 231-design subset
PROV = 0.0547
allp = sorted(list(T.p_exact) + [PROV])
k = len(allp)
holm = []
for i in range(k):
    holm.append(min(1.0, max(holm[-1] if holm else 0.0, (k - i) * allp[i])))
print("family of", k, "baselines -> Holm", [round(x, 4) for x in holm])
print("provenance p is reported from its two-instrument subset in Table S11")
