# -*- coding: utf-8 -*-
"""Choice-augmented leave-one-target-out selection (Supplementary Table S14).

The rule space varies the first axis, the sign of the compactness term, six weight
triples and the presence of the contact-recovery term, giving 72 rules. For each
held-out target the rule with the best training macro AP on the other eight is
applied once to the held-out target.
"""
import itertools
import os

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def ap(y, s):
    order = np.argsort(-np.asarray(s, float), kind="stable")
    hits = np.asarray(y, float)[order]
    tp = np.cumsum(hits)
    return float(((tp / np.arange(1, len(hits) + 1)) * hits).sum() / hits.sum())


def dedupe(grid, axes, signs, third):
    """Keep one representative of every mathematically distinct rule.

    Two entries are equivalent when the weight a feature effectively carries is
    identical after normalisation: a zero weight makes that feature's sign
    irrelevant, and a zero third weight makes its presence irrelevant.
    """
    seen, keep = set(), []
    for params in grid:
        a, w, s, t = params
        w1, w2, w3 = w
        coeff = {a: w1, "rim": (1.0 if s == "negative" else -1.0) * w2}
        if third[t]:
            coeff["fnat"] = w3
        coeff = {k: v for k, v in coeff.items() if v != 0}
        m = max(abs(v) for v in coeff.values())
        key = (a, tuple(sorted((k, round(v / m, 6)) for k, v in coeff.items())))
        if key in seen:
            continue
        seen.add(key)
        keep.append(params)
    return keep


def main():
    c = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
    c["h"] = c.h.astype(float)
    g = c.groupby("target")
    c["r_t2b"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
    c["r_ips"] = g.ipsae_mean.transform(lambda s: s.rank(pct=True))
    c["r_irms"] = g.irms_mean.transform(lambda s: (-s).rank(pct=True))
    c["r_pos"] = g.support_contacts.transform(lambda s: s.rank(pct=True))
    c["r_neg"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
    c["r_fnat"] = g.fnat_min.transform(lambda s: s.rank(pct=True))

    axes = {"t2b": "r_t2b", "ipsae": "r_ips", "irms": "r_irms"}
    weights = [(2, 1, 1), (2, 0, 1), (1, 1, 0), (2, 1, 0), (4, 1, 1), (1, 2, 2)]
    signs = {"negative": "r_neg", "positive": "r_pos"}
    third = {"with": "r_fnat", "without": None}
    grid = list(itertools.product(axes, weights, signs, third))
    print("entries in the augmented grid:", len(grid))
    space = dedupe(grid, axes, signs, third)
    print("mathematically distinct rules:", len(space))

    def build(params):
        a, w, s, t = params
        w1, w2, w3 = w
        value = w1 * c[axes[a]] + w2 * c[signs[s]]
        if third[t]:
            value = value + w3 * c[third[t]]
        return value / (w1 + w2 + w3)

    frozen = (c.r_t2b + 0.5 * c.r_neg + 0.5 * c.r_fnat) / 2.0
    c["_frozen"] = frozen
    base = float(np.mean([ap(x.h.values, x._frozen.values) for _, x in c.groupby("target")
                          if x.h.sum() > 0]))
    print(f"frozen rule macro AP: {base:.3f}")

    held, picked, firsts = [], [], []
    for hold in sorted(c.target.unique()):
        best, best_ap = None, -1.0
        for params in space:
            c["_cand"] = build(params)
            train = c[c.target != hold]
            m = float(np.mean([ap(x.h.values, x._cand.values) for _, x in train.groupby("target")
                               if x.h.sum() > 0]))
            if m > best_ap:
                best_ap, best = m, params
        c["_cand"] = build(best)
        hold_frame = c[c.target == hold]
        if hold_frame.h.sum() == 0:
            continue
        held.append(ap(hold_frame.h.values, hold_frame._cand.values))
        firsts.append(int(hold_frame.loc[hold_frame._cand.idxmax(), "h"]))
        picked.append(best)
        print(f"  held out {hold:<14} picked {best[0]}/{best[2]}/{best[3]:<7} held-out {held[-1]:.3f}")

    print(f"\nchoice-augmented LOTO macro AP: {np.mean(held):.3f} over {len(held)} folds")
    print(f"difference from the frozen rule: {np.mean(held) - base:+.3f}")
    print(f"held-out first-place heads: {sum(firsts)} of {len(firsts)}")


if __name__ == "__main__":
    main()
