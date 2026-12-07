# -*- coding: utf-8 -*-
"""Head-definition sensitivity of the within-bound comparison."""
import numpy as np
import pandas as pd

D = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\SUBMISSION_PACKAGE\04_code_and_data\data"
C = pd.read_csv(D + r"\COHORT_238.csv")
G = C.groupby("target")
C["a"] = G.t2b_q25.transform(lambda s: s.rank(pct=True))
C["b"] = G.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = G.fnat_min.transform(lambda s: s.rank(pct=True))
C["zf"] = (C.a + 0.5 * C.b + 0.5 * C.c) / 2


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(df, col):
    return round(float(np.mean([ap(f.h.values, f[col].values) for _, f in df.groupby("target") if f.h.sum() > 0])), 3)


def with_rule(mode, frac=None, k=None):
    X = C.copy()
    X["h2"] = 0.0
    for t, f in X.groupby("target"):
        if mode == "frac":
            kk = max(1, int(np.ceil(frac * len(f))))
        else:
            kk = min(k, len(f))
        idx = f.nlargest(kk, "pKd_adaptyv").index
        X.loc[idx, "h2"] = 1.0
    X["h"] = X.h2
    return X


rules = [("top decile (reported)", with_rule("frac", 0.10)),
         ("top 20%", with_rule("frac", 0.20)),
         ("top 25%", with_rule("frac", 0.25)),
         ("fixed 2 per target", with_rule("k", k=2)),
         ("fixed 4 per target", with_rule("k", k=4))]
print(f"{'head rule':<24}{'heads':>7}{'composite':>11}{'mean ipSAE':>12}{'incumbent':>11}")
for name, X in rules:
    print(f"{name:<24}{int(X.h.sum()):>7}{macro(X,'zf'):>11}{macro(X,'ipsae_mean'):>12}{macro(X,'sc_s_q25'):>11}")
print("\nreported rule reproduces the cohort flags:",
      abs(macro(with_rule('frac', 0.10), 'zf') - macro(C, 'zf')) < 0.05)
