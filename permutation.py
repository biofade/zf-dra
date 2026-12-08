# -*- coding: utf-8 -*-
"""Permutation nulls and exact paired sign-flip tests used in the manuscript."""
import itertools
import sys

import numpy as np
import pandas as pd


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def label_permutation(df, score="sc_ZFDRA", n=1000, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        d = df.copy()
        d["h"] = d.groupby("target").h.transform(lambda s: rng.permutation(s.values))
        vals.append(np.mean([ap(f.h.values, f[score].values) for _, f in d.groupby("target") if f.h.sum() > 0]))
    return np.percentile(vals, 95)


def exact_sign_flip(diffs):
    d = np.asarray(diffs, float)
    obs = d.mean()
    cnt = 0
    for s in itertools.product([1, -1], repeat=len(d)):
        if abs((d * np.array(s)).mean()) >= abs(obs) - 1e-12:
            cnt += 1
    return obs, cnt / 2 ** len(d)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/COHORT_238.csv"
    df = pd.read_csv(path)
    print("95th percentile of the within-target label permutation:", round(label_permutation(df), 3))
    per = df.groupby("target").apply(
        lambda f: ap(f.h.values, f.sc_ZFDRA.values) - ap(f.h.values, f.ipsae_mean.values))
    print("exact sign-flip test vs mean ipSAE:", exact_sign_flip(per.values))
