# -*- coding: utf-8 -*-
"""Table 2: heads recovered at three experimental budgets (single ordering)."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
C = pd.read_csv(os.path.join(HERE, "data", "COHORT_238.csv"))
C["h"] = C.h.astype(float)
C["zf"] = C.sc_ZFDRA
C["ref"] = C.sc_s_q25
g = C.groupby("target")
C["two_axis"] = g.t2b_q25.transform(lambda x: x.rank(pct=True)) + 0.5 * g.support_contacts.transform(lambda x: (-x).rank(pct=True))
prev = float(np.mean([f.h.mean() for _, f in C.groupby("target")]))


def evaluate(col, frac):
    hits, prec, ceil = [], [], []
    for _, f in C.groupby("target"):
        n = len(f)
        k = max(1, int(round(frac * n))) if frac < 1 else frac
        k = min(k, n)
        o = np.argsort(-f[col].values, kind="stable")[:k]
        hits.append(f.h.values[o].sum())
        prec.append(f.h.values[o].sum() / k)
        ceil.append(min(int(f.h.sum()), k) / k)
    return float(np.mean(hits)), float(np.mean(prec)), float(np.mean(ceil))


print(f"{'budget':<12}{'assays':>7}{'hits':>7}{'P@k':>7}{'EF':>7}{'ceiling':>9}")
for label, frac, assays in [("1 per target", 1, 9), ("10 percent", 0.10, 24), ("20 percent", 0.20, 48)]:
    h, p, c = evaluate("zf", frac)
    hi, pi, _ = evaluate("ipsae_mean", frac)
    ht, pt, _ = evaluate("two_axis", frac)
    print(f"  mean ipSAE hits {hi:.2f} P@k {pi:.3f} | two-axis P@k {pt:.3f}")
    print(f"{label:<12}{assays:>7}{h:>7.2f}{p:>7.3f}{p / prev:>7.2f}{c:>9.3f}")
print("prevalence", round(prev, 4))
