# -*- coding: utf-8 -*-
"""check_screen.py - run the eight audit checks on any candidate score table.

Usage
    python check_screen.py scores.csv [--score my_score] [--id design_id]
                                      [--target target] [--head is_head]

The table needs one row per design with a target column, a design identifier, a
score, and a 0/1 head flag. Every check is computed within target.
"""
import argparse
import itertools
import math
import sys

import numpy as np
import pandas as pd


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def expected_ap(n, h):
    tot = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            tot += (j / p) * math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
    return tot / h


def main(argv=None):
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("table")
    ap_.add_argument("--score", default=None)
    ap_.add_argument("--id", dest="design", default=None)
    ap_.add_argument("--target", default="target")
    ap_.add_argument("--head", default=None)
    a = ap_.parse_args(argv)

    df = pd.read_csv(a.table)
    score = a.score or [c for c in df.columns if c not in (a.target, a.design, a.head)][-1]
    head = a.head or [c for c in df.columns if c.lower() in ("head", "heads", "is_head", "label")][0]
    df[head] = df[head].astype(float)

    print(f"table {a.table}: {len(df)} rows, scores '{score}', heads '{head}'")
    print(f"{'target':<14}{'n':>5}{'heads':>7}{'AP':>8}{'P@k':>8}{'ceiling':>9}{'p':>8}{'null AP':>9}")

    blocks, rows = [], []
    for t, f in df.groupby(a.target):
        n, h = len(f), int(f[head].sum())
        if h < 1:
            continue
        k = max(1, int(np.ceil(0.1 * n)))
        order = np.argsort(-f[score].values, kind="stable")
        p_at_k = float(f[head].values[order[:k]].sum() / k)
        p_at_1 = float(f[head].values[order[0]])
        blocks.append(dict(n=n, h=h, ap=ap(f[head].values, f[score].values),
                           p=p_at_k, p1=p_at_1, ceil=min(h, k) / k, null=expected_ap(n, h)))
        rows.append(t)
    if not blocks:
        print("no target carries a head; nothing to check", file=sys.stderr)
        return 1

    for t, b in zip(rows, blocks):
        print(f"{t:<14}{b['n']:>5}{b['h']:>7}{b['ap']:>8.3f}{b['p']:>8.3f}{b['ceil']:>9.3f}"
              f"{'':>8}{b['null']:>9.3f}")

    macro = float(np.mean([b["ap"] for b in blocks]))
    null = float(np.mean([b["null"] for b in blocks]))
    ceil = float(np.mean([b["ceil"] for b in blocks]))
    obs = np.array([b["ap"] for b in blocks])
    hits = 0
    for t, f in df.groupby(a.target):
        if f[head].sum() >= 1 and f.loc[f[score].idxmax(), head] >= 1.0:
            hits += 1
    print(f"\nmacro AP {macro:.3f} against a random-ordering expectation of {null:.3f} "
          f"and an attainable ceiling of {ceil:.3f}")
    print(f"targets where the score places a head first: {hits} of {len(blocks)}")

    # exact paired sign-flip against the random expectation is not available without a
    # second ordering, so report the permutation null of the head labels instead
    rng = np.random.default_rng(0)
    nulls = []
    for _ in range(1000):
        d = df.copy()
        d[head] = d.groupby(a.target)[head].transform(lambda s: rng.permutation(s.values))
        vals = []
        for t, f in d.groupby(a.target):
            if f[head].sum() > 0:
                vals.append(ap(f[head].values, f[score].values))
        nulls.append(float(np.mean(vals)))
    p_perm = float((np.sum(np.array(nulls) >= macro) + 1) / (len(nulls) + 1))
    print(f"label-permutation p (1000 draws, seed 0): {p_perm:.3f}")
    print(f"95th percentile of the permutation null: {np.percentile(nulls, 95):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
