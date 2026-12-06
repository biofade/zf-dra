# -*- coding: utf-8 -*-
"""Leave-one-target-out selection over a choice-augmented rule space.

The space adds the three construction choices that the original 41-rule grid held fixed:
the first axis, the sign of the compactness term and whether the third axis is present.
"""
import itertools
import os

import numpy as np
import pandas as pd

D = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\SUBMISSION_PACKAGE\04_code_and_data\data"
SUP = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\SUBMISSION_PACKAGE\03_supplementary"
C = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
C["h"] = C.h.astype(float)


def rk(s):
    return s.rank(pct=True)


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


G = C.groupby("target")
C["r_t2b"] = G.t2b_q25.transform(rk)
C["r_ips"] = G.ipsae_mean.transform(rk)
C["r_irms"] = G.irms_mean.transform(lambda s: (-s).rank(pct=True))
C["r_pos"] = G.support_contacts.transform(rk)
C["r_neg"] = G.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["r_fnat"] = G.fnat_min.transform(rk)

AXES = {"t2b": "r_t2b", "ipsae": "r_ips", "irms": "r_irms"}
WEIGHTS = [(2, 1, 1), (2, 0, 1), (1, 1, 0), (2, 1, 0), (4, 1, 1), (1, 2, 2)]
SIGNS = {"negative": "r_neg", "positive": "r_pos"}
THIRD = {"with": "r_fnat", "without": None}


def build(params):
    a, w, s, t = params
    w1, w2, w3 = w
    total = w1 + w2 + w3
    v = w1 * C[AXES[a]] + w2 * C[SIGNS[s]]
    if THIRD[t]:
        v = v + w3 * C[THIRD[t]]
    return v / total


SPACE = list(itertools.product(AXES, WEIGHTS, SIGNS, THIRD))
print("rules in the augmented space:", len(SPACE))

TARGETS = sorted(C.target.unique())
frozen = (2, 1, 1)  # published weights
frozen_v = (C.r_t2b + 0.5 * C.r_neg + 0.5 * C.r_fnat) / 2.0
frozen_ap, _ = np.mean([ap(g.h.values, frozen_v[g.index].values) for t, g in C.groupby("target")
                        if g.h.sum() > 0]), None
print(f"frozen rule macro AP: {frozen_ap:.3f}")

held = []
picked = []
for hold in TARGETS:
    train = C[C.target != hold]
    best, best_ap = None, -1
    for params in SPACE:
        v = build(params)
        aps = [ap(g.h.values, v[g.index].values) for t, g in train.groupby("target") if g.h.sum() > 0]
        m = float(np.mean(aps))
        if m > best_ap:
            best_ap, best = m, params
    v = build(best)
    g = C[C.target == hold]
    if g.h.sum() == 0:
        continue
    held.append(ap(g.h.values, v[g.index].values))
    picked.append(best)
    print(f"  held out {hold:<14} picked {best[0]}/{best[2]}/{'third' if best[3]=='with' else 'no third'} "
          f"(train AP {best_ap:.3f}) held-out AP {held[-1]:.3f}")

loto = float(np.mean(held))
print(f"\nchoice-augmented LOTO macro AP: {loto:.3f} over {len(held)} folds")
print(f"difference from the frozen rule: {loto - frozen_ap:+.3f}")

T = pd.DataFrame({"target": [t for t in TARGETS if t in C[C.h > 0].target.unique()][:len(held)],
                  "held_out_AP": held,
                  "selected_rule": ["/".join([p[0], str(p[1]), p[2], p[3]]) for p in picked]})
T.to_csv(os.path.join(SUP, "Table_S14_choice_augmented_loto.csv"), index=False)
pd.DataFrame(T).to_csv(os.path.join(D, "TABLE_S14_choice_augmented_loto.csv"), index=False)
print("\nsaved S14")
