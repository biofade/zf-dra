# -*- coding: utf-8 -*-
"""Reproduce the headline numbers of the manuscript from the released tables.

Usage:  python evaluate.py

Reads   data/COHORT_238.csv, data/TABLE_S10_delivered_order.csv,
        data/TABLE_S11_released_final_ranking_instruments.csv
Writes  nothing; prints macro AP, paired bootstrap intervals and the sign test.

Dependencies are pinned in requirements.txt.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def average_precision(y, s):
    order = np.argsort(-np.asarray(s, float), kind="stable")
    hits = np.asarray(y, float)[order]
    tp = np.cumsum(hits)
    return float(((tp / np.arange(1, len(hits) + 1)) * hits).sum() / hits.sum())


def macro_ap(frame, column):
    per_target = [average_precision(g.h.values, g[column].values)
                  for _, g in frame.groupby("target") if g.h.sum() > 0]
    return float(np.mean(per_target)), per_target


def paired(a, b, n_boot=1000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    d = d[~np.isnan(d)]
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins, ties, losses = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
    n = wins + losses
    from math import comb
    p = 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n if n else 1.0
    return d.mean(), lo, hi, wins, ties, losses, p


def main():
    cohort = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
    cohort["h"] = cohort.h.astype(float)
    cohort["irms_mean_neg"] = -cohort["irms_mean"]
    print(f"cohort: {len(cohort)} designs / {cohort.target.nunique()} targets / "
          f"{int(cohort.h.sum())} heads")

    for label, column in [("composite", "sc_ZFDRA"), ("mean ipSAE", "ipsae_mean"),
                          ("incumbent q25", "sc_s_q25"), ("interface RMSD (negated)", "irms_mean_neg")]:
        value, _ = macro_ap(cohort, column)
        print(f"  macro AP, {label:<14} {value:.3f}")

    print("\npaired comparison against the composite")
    pairs = [("mean ipSAE", "ipsae_mean"), ("incumbent q25", "sc_s_q25")]
    for label, column in pairs:
        rows = []
        for target, g in cohort.groupby("target"):
            if g.h.sum() == 0:
                continue
            rows.append((average_precision(g.h.values, g.sc_ZFDRA.values),
                         average_precision(g.h.values, g[column].values)))
        zf, base = zip(*rows)
        m, lo, hi, w, t, l, p = paired(zf, base)
        print(f"  vs {label:<14} {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {w}/{t}/{l}  p={p:.3f}")


if __name__ == "__main__":
    main()
