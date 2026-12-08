# -*- coding: utf-8 -*-
"""check_screen.py - audit an early-recognition screen on any candidate score table.

Usage
    python check_screen.py scores.csv --score my_score --head is_head
                              [--target target] [--id design_id] [--exact]

The table needs one row per design with a target column, a design identifier, a
score and a 0/1 head flag. Reported per target: the endpoint (average precision),
precision at k = ceil(0.1 n), the attainable ceiling, and the random-ordering
expectation of AP. For a single-target table small enough to enumerate, the exact
null over all head placements is reported (Table 3 of the manuscript is reproduced
this way, p = 0.0416 over C(36,4) = 58,905 placements); otherwise a 1,000-draw
label permutation gives the null and its 95th percentile.
"""
import argparse
import itertools
import math
import sys

import numpy as np
import pandas as pd

EXACT_LIMIT = 2_000_000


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


def exact_null(n, h, observed):
    """Exact distribution of AP over all C(n, h) head placements (score order fixed)."""
    aps = np.empty(math.comb(n, h))
    i = 0
    for pos in itertools.combinations(range(n), h):
        aps[i] = np.mean([(j + 1) / (p + 1) for j, p in enumerate(pos)])
        i += 1
    p = float((aps >= observed - 1e-12).mean())
    return p, float(np.percentile(aps, 95)), float(aps.mean()), len(aps)


def main(argv=None):
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("table")
    ap_.add_argument("--score", default=None)
    ap_.add_argument("--id", dest="design", default=None)
    ap_.add_argument("--target", default="target")
    ap_.add_argument("--head", default=None)
    ap_.add_argument("--exact", action="store_true",
                     help="force exact enumeration for single-target tables")
    a = ap_.parse_args(argv)

    df = pd.read_csv(a.table)
    if a.score is None or a.head is None:
        print("--score and --head are required: the checker never guesses which column is which",
              file=sys.stderr)
        return 2
    score, head = a.score, a.head
    for col in (a.target, score, head):
        if col not in df.columns:
            print(f"column '{col}' not in {a.table}; columns are {list(df.columns)}", file=sys.stderr)
            return 2
    if df[score].isna().any():
        print(f"{int(df[score].isna().sum())} rows have no score; drop or impute them first",
              file=sys.stderr)
        return 2
    if not set(df[head].dropna().unique()) <= {0, 1, 0.0, 1.0}:
        print(f"'{head}' must be 0/1", file=sys.stderr)
        return 2
    df[head] = df[head].astype(float)

    print(f"table {a.table}: {len(df)} rows, scores '{score}', heads '{head}'")
    print(f"{'target':<14}{'n':>5}{'heads':>7}{'AP':>8}{'P@k':>8}{'ceiling':>9}{'null AP':>9}")

    blocks, rows = [], []
    for t, f in df.groupby(a.target):
        n, h = len(f), int(f[head].sum())
        if h < 1:
            continue
        k = max(1, int(np.ceil(0.1 * n)))
        order = np.argsort(-f[score].values, kind="stable")
        p_at_k = float(f[head].values[order[:k]].sum() / k)
        blocks.append(dict(n=n, h=h, ap=ap(f[head].values, f[score].values),
                           p=p_at_k, ceil=min(h, k) / k, null=expected_ap(n, h)))
        rows.append(t)
    if not blocks:
        print("no target carries a head; nothing to check", file=sys.stderr)
        return 1

    for t, b in zip(rows, blocks):
        print(f"{t:<14}{b['n']:>5}{b['h']:>7}{b['ap']:>8.3f}{b['p']:>8.3f}{b['ceil']:>9.3f}"
              f"{b['null']:>9.3f}")

    macro = float(np.mean([b["ap"] for b in blocks]))
    null = float(np.mean([b["null"] for b in blocks]))
    ceil = float(np.mean([b["ceil"] for b in blocks]))
    hits = 0
    for t, f in df.groupby(a.target):
        if f[head].sum() >= 1 and f.loc[f[score].idxmax(), head] >= 1.0:
            hits += 1
    print(f"\nmacro AP {macro:.3f} against a random-ordering expectation of {null:.3f} "
          f"and an attainable ceiling of {ceil:.3f}")
    print(f"targets where the score places a head first: {hits} of {len(blocks)}")

    if len(blocks) == 1 and math.comb(blocks[0]["n"], blocks[0]["h"]) <= EXACT_LIMIT:
        p, q95, mean, total = exact_null(blocks[0]["n"], blocks[0]["h"], blocks[0]["ap"])
        print(f"exact null over {total:,} head placements: mean AP {mean:.4f}, "
              f"95th percentile {q95:.4f}, exact p {p:.4f}")
        return 0
    if a.exact:
        print("exact enumeration requested but the table has several targets or is too large",
              file=sys.stderr)
        return 2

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
