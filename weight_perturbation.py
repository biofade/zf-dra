# -*- coding: utf-8 -*-
"""Table S18: factor-of-two weight perturbations of the composite."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
g = C.groupby("target")
C["a"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(w):
    s = (w[0] * C.a + w[1] * C.b + w[2] * C.c) / sum(w)
    return round(float(np.mean([ap(f.h.values, s.loc[f.index].values)
                                for _, f in C.groupby("target") if f.h.sum() > 0])), 3)


base = (0.5, 0.25, 0.25)
rows = [dict(setting="baseline", w_t2b=0.5, w_comp=0.25, w_rec=0.25, macro_AP=macro(base))]
for name, idx, factor in [("w_t2b x0.5", 0, 0.5), ("w_t2b x2.0", 0, 2.0),
                          ("w_comp x0.5", 1, 0.5), ("w_comp x2.0", 1, 2.0),
                          ("w_rec x0.5", 2, 0.5), ("w_rec x2.0", 2, 2.0)]:
    w = list(base)
    w[idx] *= factor
    norm = [round(x / sum(w), 4) for x in w]
    rows.append(dict(setting=name, w_t2b=norm[0], w_comp=norm[1], w_rec=norm[2],
                     macro_AP=macro(tuple(w))))
df = pd.DataFrame(rows)
print(df.to_string(index=False))
df.to_csv(os.path.join(HERE, "data", "TABLE_S18_weight_perturbation.csv"), index=False)
print("range:", df.macro_AP.min(), "-", df.macro_AP.max())
