# -*- coding: utf-8 -*-
"""Verify the SAbDab external check directly from the shipped table."""
import os

import numpy as np
import pandas as pd

SUP = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\SUBMISSION_PACKAGE\03_supplementary"
d = pd.read_csv(os.path.join(SUP, "Table_S16_external_sabdab.csv"))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


rows = []
for feat, sign in [("n_contacts", -1), ("n_iface_res_b", -1), ("gini_contacts", +1), ("frac_satisfied", +1)]:
    aps = []
    for ag, x in d.groupby("antigen"):
        n = len(x)
        k = max(1, int(np.ceil(0.1 * n)))
        y = (x.pKd >= x.pKd.nlargest(k).min()).astype(int)
        if y.sum() == 0 or y.sum() == n:
            continue
        aps.append(ap(y.values, sign * x[feat].values))
    rows.append((feat, round(float(np.mean(aps)), 3), len(aps)))

print("complexes:", len(d), "| antigens:", d.antigen.nunique())
for f, v, n in rows:
    print(f"  {f:<16} AUPRC {v:.3f}  (n={n})")
expect = {"n_contacts": 0.271, "n_iface_res_b": 0.300, "gini_contacts": 0.344, "frac_satisfied": 0.329}
ok = all(abs(v - expect[f]) < 0.002 for f, v, _ in rows)
print("matches the manuscript values:", ok)
