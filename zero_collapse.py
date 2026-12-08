# -*- coding: utf-8 -*-
"""Zero-collapse statistics: per-architecture zero rates, design-level rates, and
the effect of dropping zero-ipSAE runs on mean-ipSAE ranking (Table S3, Figure 2a)."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
P = pd.read_parquet(os.path.join(DATA, "SCORES_CANONICAL.parquet"))
C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
cohort = set(C.uuid)

rows = []
for m, f in P.groupby("cofolding_model"):
    rows.append(dict(architecture=m, runs=len(f), designs=f.uuid.nunique(),
                     zero_ipsae_pct=round(100 * (f.ipsae_min == 0).mean(), 1),
                     zero_fnat_pct=round(100 * (f.dockq_fnat == 0).mean(), 1)))
S = pd.DataFrame(rows).sort_values("zero_ipsae_pct", ascending=False)
S.loc[len(S)] = dict(architecture="all", runs=len(P), designs=P.uuid.nunique(),
                     zero_ipsae_pct=round(100 * (P.ipsae_min == 0).mean(), 1),
                     zero_fnat_pct=round(100 * (P.dockq_fnat == 0).mean(), 1))
P["any_zero"] = P.ipsae_min == 0
P["worst_fnat_zero"] = P.dockq_fnat == 0
design = P.groupby("uuid").agg(any_zero=("any_zero", "max"), worst_fnat_zero=("worst_fnat_zero", "max"))
design["in_cohort"] = design.index.isin(cohort)
S2 = pd.DataFrame([
    dict(architecture="all designs", runs=np.nan, designs=len(design),
         zero_ipsae_pct=np.nan, zero_fnat_pct=np.nan,
         designs_any_zero_ipsae_pct=round(100 * design.any_zero.mean(), 1),
         designs_worst_fnat_zero_pct=round(100 * design.worst_fnat_zero.mean(), 1)),
    dict(architecture="evaluated cohort", runs=np.nan, designs=int(design.in_cohort.sum()),
         zero_ipsae_pct=np.nan, zero_fnat_pct=np.nan,
         designs_any_zero_ipsae_pct=round(100 * design[design.in_cohort].any_zero.mean(), 1),
         designs_worst_fnat_zero_pct=round(100 * design[design.in_cohort].worst_fnat_zero.mean(), 1)),
])
S = pd.concat([S, S2], ignore_index=True)
S.to_csv(os.path.join(DATA, "TABLE_S3_predictor_collapse.csv"), index=False)
print(S.to_string(index=False))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


base = P.groupby(["target", "uuid"]).ipsae_min.mean().reset_index()
pos = P[P.ipsae_min > 0].groupby(["target", "uuid"]).ipsae_min.mean().reset_index()
merged = base.merge(C[["uuid", "h"]], on="uuid", how="inner").rename(columns={"ipsae_min": "s_all"})
merged = merged.merge(pos.rename(columns={"ipsae_min": "s_pos"})[["uuid", "s_pos"]], on="uuid", how="left")
aps = {}
for col in ("s_all", "s_pos"):
    vals = []
    for t, f in merged.groupby("target"):
        if f.h.sum() > 0:
            vals.append(ap(f.h.values, f[col].fillna(-np.inf).values))
    aps[col] = np.mean(vals)
print("\nmean-ipSAE macro AP with zeros:", round(aps["s_all"], 4),
      "without:", round(aps["s_pos"], 4))

swapped = overlap = union = 0
for t, f in merged.groupby("target"):
    h = int(f.h.sum())
    if h == 0:
        continue
    a = set(f.nlargest(h, "s_all").uuid)
    b = set(f.nlargest(h, "s_pos").uuid)
    overlap += len(a & b)
    union += len(a | b)
    swapped += len(a - b)
print("top-of-list slots swapped:", swapped, "intersection:", overlap, "union:", union,
      "Jaccard:", round(overlap / union, 4))

d = []
for t, f in merged.groupby("target"):
    if f.h.sum() == 0:
        continue
    d.append(ap(f.h.values, f.s_all.values) - ap(f.h.values, f.s_pos.fillna(-np.inf).values))
d = np.array(d)
rng = np.random.default_rng(0)
boots = [np.mean(rng.choice(d, len(d))) for _ in range(2000)]
print("paired AP difference zeros kept minus dropped: %+.3f [%.3f, %.3f]" %
      (d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)))
