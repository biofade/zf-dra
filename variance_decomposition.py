# -*- coding: utf-8 -*-
"""Variance decomposition and cross-architecture head overlap."""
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
    between = float(dm.var())
    rows.append(dict(model=m, runs=len(f), between_design_var=round(between, 5),
                     within_design_var=round(within, 5),
                     within_share=round(within / (within + between), 3)))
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
print("median within-design share", round(float(V.within_share.median()), 3),
      "range", round(float(V.within_share.min()), 3), "-", round(float(V.within_share.max()), 3))

js = [len(heads[a] & heads[b]) / len(heads[a] | heads[b])
      for a, b in itertools.combinations(heads, 2)]
print("across-model head-set Jaccard: median", round(float(np.median(js)), 3),
      "range", round(float(min(js)), 3), "-", round(float(max(js)), 3))
