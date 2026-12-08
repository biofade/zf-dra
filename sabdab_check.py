# -*- coding: utf-8 -*-
"""Deduplicated SAbDab check with the random-head null and permutation p (Table S16b)."""
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(os.path.join(HERE, "data", "TABLE_S16_external_sabdab.csv"))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def expected_random_ap(n, h):
    tot = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            tot += (j / p) * math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
    return tot / h


blocks = []
for ag, x in d.groupby("antigen"):
    if len(x) < 10:
        continue
    k = max(1, int(np.ceil(0.1 * len(x))))
    y = (x.pKd >= x.pKd.nlargest(k, keep="all").min()).astype(int).values
    if 0 < y.sum() < len(y):
        blocks.append((x, y))
null = float(np.mean([expected_random_ap(len(x), int(y.sum())) for x, y in blocks]))
rng = np.random.default_rng(0)
print("complexes:", sum(len(x) for x, _ in blocks), "| antigens:", len(blocks), "| null:", round(null, 3))
for feat, sign in [("n_contacts", -1), ("n_iface_res_b", -1), ("gini_contacts", 1), ("frac_satisfied", 1)]:
    obs = float(np.mean([ap(y, sign * x[feat].values) for x, y in blocks]))
    perm = []
    for _ in range(1000):
        perm.append(np.mean([ap(rng.permutation(y), sign * x[feat].values) for x, y in blocks]))
    p = float((np.sum(np.array(perm) >= obs) + 1) / (len(perm) + 1))
    print(f"{feat:<16} AUPRC {obs:.3f}  p_perm {p:.3f}")
