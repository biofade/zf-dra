# -*- coding: utf-8 -*-
"""Variance decomposition and cross-architecture head overlap.

The within-design share is computed inside each target, because designs are ranked
within target: for every architecture and target, the mean within-design variance
across runs is divided by that mean plus the between-design variance of the design
means. The pooled share (between-design variance taken across the whole cohort) is
reported alongside for comparison.
"""
import itertools
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
P = pd.read_parquet(os.path.join(DATA, "SCORES_CANONICAL.parquet"))
C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
name = C.set_index("uuid")["full_name"].to_dict()
P["full_name"] = P["uuid"].map(name)
P = P.dropna(subset=["full_name"])
col, model, design = "ipsae_min", "cofolding_model", "full_name"

rows, heads = [], {}
tgt = C.set_index("full_name")["target"].to_dict()
for m, f in P.groupby(model):
    dm = f.groupby(design)[col].mean()
    within = float(f.groupby(design)[col].var().mean())
    between_pooled = float(dm.var())
    by_target = []
    for t, ft in f.groupby("target"):
        dmt = ft.groupby(design)[col].mean()
        if len(dmt) < 5:
            continue
        w = float(ft.groupby(design)[col].var().mean())
        b = float(dmt.var())
        by_target.append(w / (w + b))
    rows.append(dict(model=m, runs=len(f), targets=len(by_target),
                     within_design_var=round(within, 5),
                     between_design_var_pooled=round(between_pooled, 5),
                     within_share_pooled=round(within / (within + between_pooled), 3),
                     within_share=round(float(np.mean(by_target)), 3)))
    d = pd.DataFrame({"s": dm})
    d["target"] = d.index.map(tgt)
    sel = []
    for t, x in d.dropna(subset=["target"]).groupby("target"):
        k = max(1, int(np.ceil(0.1 * len(x))))
        sel += list(x.nlargest(k, "s").index)
    heads[m] = set(sel)

V = pd.DataFrame(rows).sort_values("within_share")
V.to_csv(os.path.join(DATA, "VARIANCE_DECOMPOSITION.csv"), index=False)
print(V.to_string(index=False))
print("within-target share: median", round(float(V.within_share.median()), 3),
      "range", round(float(V.within_share.min()), 3), "-", round(float(V.within_share.max()), 3))
print("pooled share: median", round(float(V.within_share_pooled.median()), 3),
      "range", round(float(V.within_share_pooled.min()), 3), "-",
      round(float(V.within_share_pooled.max()), 3))

js = [len(heads[a] & heads[b]) / len(heads[a] | heads[b])
      for a, b in itertools.combinations(heads, 2)]
print("across-model head-set Jaccard: median", round(float(np.median(js)), 3),
      "range", round(float(min(js)), 3), "-", round(float(max(js)), 3))

# within-model seed split: two disjoint seed halves of the same architecture
seed_js = []
for m, f in P.groupby(model):
    seeds = sorted(f["seed"].unique())
    if len(seeds) < 4:
        continue
    sets = []
    for half in (seeds[::2], seeds[1::2]):
        d = f[f["seed"].isin(half)].groupby([design, "target"])[col].mean().reset_index()
        sel = set()
        for t, x in d.groupby("target"):
            k = max(1, int(np.ceil(0.1 * len(x))))
            sel |= set(x.nlargest(k, col)[design])
        sets.append(sel)
    seed_js.append(len(sets[0] & sets[1]) / len(sets[0] | sets[1]))
print("within-model seed-split Jaccard: median", round(float(np.median(seed_js)), 3),
      "range", round(float(min(seed_js)), 3), "-", round(float(max(seed_js)), 3))
