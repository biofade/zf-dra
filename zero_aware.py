# -*- coding: utf-8 -*-
"""zero_aware.py - does a zero-aware aggregation survive the audit?

Finding 1 of the manuscript is that about a fifth of cofolding runs return
ipSAE = 0 and that deleting those runs costs macro average precision.  This
script asks the constructive question: can the zero runs be used rather than
only counted, i.e. does a zero-aware first axis beat the zero-inclusive
25th percentile under the same audit?

Variants of the first axis (all within target):
  q25_incl   the manuscript axis: 25th percentile of all runs
  q25_nz     25th percentile of the non-zero runs
  p_nz       fraction of runs above zero
  two_part   mean of the within-target ranks of p_nz and q25_nz
  frac_0.3   fraction of runs above 0.3

Each variant is entered into the same composite skeleton
  0.5 * rank(axis) + 0.25 * rank(compactness, negated) + 0.25 * rank(fnat_min)
and audited with macro AP, paired inference against mean ipSAE and against the
manuscript composite, and leave-one-target-out re-selection over a small rule
grid.  Outputs a markdown report and a CSV of per-design scores.
"""
import itertools
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
# default data directory: the archive beside this script, or its own data/ folder
_CANDIDATES = [os.path.join(HERE, "data"),
               os.path.join(HERE, "..", "data"),
               os.path.join(HERE, "..", "SUBMISSION_PACKAGE", "04_code_and_data", "data")]
DATA = next((os.path.abspath(p) for p in _CANDIDATES if os.path.isdir(p)), None)
if DATA is None:
    raise SystemExit("could not find the archive data directory; pass --data")
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    if yy.sum() == 0:
        return np.nan
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(frame, col):
    return float(np.mean([ap(f.h.values, f[col].values) for _, f in frame.groupby("target")
                          if f.h.sum() > 0]))


def per_target(frame, col):
    return np.array([ap(f.h.values, f[col].values) for _, f in frame.groupby("target")
                     if f.h.sum() > 0])


def paired(a, b, n_boot=1000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins, ties, losses = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
    from math import comb
    n = wins + losses
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.0
    # exact sign flip
    obs = abs(d.mean())
    cnt = 0
    for signs in itertools.product([-1, 1], repeat=len(d)):
        if abs(np.mean(d * np.asarray(signs))) >= obs - 1e-12:
            cnt += 1
    return d.mean(), lo, hi, wins, ties, losses, p, cnt / 2 ** len(d)


import argparse

_ap = argparse.ArgumentParser()
_ap.add_argument("--data", default=None, help="archive data directory")
_ap.add_argument("--out", default=None, help="output directory")
_args = _ap.parse_args()
if _args.data:
    DATA = os.path.abspath(_args.data)
if _args.out:
    OUT = os.path.abspath(_args.out)
    os.makedirs(OUT, exist_ok=True)

C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
P = pd.read_parquet(os.path.join(DATA, "SCORES_CANONICAL.parquet"))
P = P[P.uuid.isin(set(C.uuid))]

rows = []
for (target, uuid), g in P.groupby(["target", "uuid"]):
    v = g.ipsae_target_to_binder.values
    nz = v[v > 0]
    rows.append({
        "uuid": uuid,
        "target": target,
        "q25_incl": float(np.quantile(v, 0.25)),
        "q25_nz": float(np.quantile(nz, 0.25)) if len(nz) else 0.0,
        "min_nz": float(nz.min()) if len(nz) else 0.0,
        "p_nz": float(np.mean(v > 0)),
        "frac_0.2": float(np.mean(v > 0.2)),
        "frac_0.3": float(np.mean(v > 0.3)),
        "frac_0.5": float(np.mean(v > 0.5)),
        "n_runs": len(v),
    })
A = pd.DataFrame(rows)
C = C.merge(A, on=["uuid", "target"], how="left")
print("designs:", len(C), "| q25_incl matches t2b_q25:",
      float(np.abs(C.q25_incl - C.t2b_q25).max()))

# within-target ranks
for col in ("q25_incl", "q25_nz", "p_nz", "frac_0.2", "frac_0.3", "frac_0.5", "min_nz"):
    C["r_" + col] = C.groupby("target")[col].transform(lambda s: s.rank(pct=True))
C["r_comp"] = C.groupby("target").support_contacts.transform(lambda s: (-s).rank(pct=True))
C["r_fnat"] = C.groupby("target").fnat_min.transform(lambda s: s.rank(pct=True))
C["r_mean_ip"] = C.groupby("target").ipsae_mean.transform(lambda s: s.rank(pct=True))
C["r_mean_min"] = C.groupby("target").ipsae_mean.transform(lambda s: s.rank(pct=True))

# two-part axis: rank average of p_nz and q25_nz
C["two_part"] = 0.5 * C.r_p_nz + 0.5 * C.r_q25_nz

AXES = ["q25_incl", "q25_nz", "p_nz", "frac_0.3", "two_part"]
WEIGHTS = [(2, 1, 1), (1, 1, 1), (1, 1, 0)]


def composite(axis, w, frame=None):
    f = C if frame is None else frame
    a = axis if axis == "two_part" else "r_" + axis
    return (w[0] * f[a] + w[1] * f.r_comp + w[2] * f.r_fnat) / sum(w)


results = []
for axis in AXES:
    for w in WEIGHTS:
        name = f"{axis} @{w[0]}:{w[1]}:{w[2]}"
        C["_s"] = composite(axis, w)
        results.append({"rule": name, "axis": axis, "weights": w,
                        "macro_ap": round(macro(C, "_s"), 3),
                        "firsts": int(sum(int(f.loc[f._s.idxmax(), "h"]) for _, f in C.groupby("target")))})
R = pd.DataFrame(results).sort_values("macro_ap", ascending=False)
print(R.to_string(index=False))

# reference scores
C["_zf"] = C.sc_ZFDRA
C["_mean"] = C.ipsae_mean
print("\nreferences: composite 0.586, mean ipSAE 0.445, q25 reference 0.422")

# paired inference for the two best zero-aware variants against mean ipSAE and the manuscript composite
best = R[R.axis.isin(["q25_nz", "p_nz", "frac_0.3", "two_part"])].head(3)
lines = []
for _, r in best.iterrows():
    C["_s"] = composite(r.axis, r.weights)
    for base, col in (("mean ipSAE", "ipsae_mean"), ("manuscript composite", "sc_ZFDRA")):
        m, lo, hi, wi, ti, lo_, p, pe = paired(per_target(C, "_s"), per_target(C, col))
        lines.append((r.rule, base, m, lo, hi, f"{wi}/{ti}/{lo_}", p, pe))
        print(f"{r.rule:<28} vs {base:<22} {m:+.3f} [{lo:+.3f},{hi:+.3f}] "
              f"{wi}/{ti}/{lo_} sign p {p:.3f} exact {pe:.4f}")

# leave-one-target-out re-selection over the variant grid
rules = [(axis, w) for axis in AXES for w in WEIGHTS]
folds = []
for hold in sorted(C.target.unique()):
    train = C[C.target != hold]
    best_ap, best_rule = -np.inf, None
    for axis, w in rules:
        train = train.copy()
        train["_s"] = composite(axis, w, train)
        v = macro(train, "_s")
        if v > best_ap:
            best_ap, best_rule = v, (axis, w)
    te = C[C.target == hold].copy()
    te["_s"] = composite(best_rule[0], best_rule[1], te)
    folds.append({"held_out": hold, "rule": f"{best_rule[0]}@{best_rule[1]}",
                  "test_ap": round(ap(te.h.values, te._s.values), 3),
                  "first_is_head": int(te.loc[te._s.idxmax(), "h"])})
F = pd.DataFrame(folds)
print("\nLOTO over the zero-aware rule grid:")
print(F.to_string(index=False))
print(f"mean held-out AP {F.test_ap.mean():.3f} | firsts {int(F.first_is_head.sum())}/{len(F)}")
print("manuscript references: LOTO 0.540 (6/9), choice-augmented 0.512 (5/9)")

# head-rule sensitivity for the best rule under a 20% head definition
best_rule = R.iloc[0]
C["_s"] = composite(best_rule.axis, best_rule.weights)
ap20 = []
for t, f in C.groupby("target"):
    k = max(1, int(round(0.2 * len(f))))
    h20 = set(f.nlargest(k, "pKd_adaptyv").uuid)
    y = f.uuid.isin(h20).astype(float)
    ap20.append(ap(y.values, f._s.values))
print(f"\n20%-head sensitivity for {best_rule.rule}: {np.mean(ap20):.3f}")

# write outputs
R.to_csv(os.path.join(OUT, "zero_aware_rules.csv"), index=False)
F.to_csv(os.path.join(OUT, "zero_aware_loto.csv"), index=False)
C[["uuid", "target", "h"] + [c for c in C.columns if c.startswith("r_") or c in
                             ("q25_incl", "q25_nz", "p_nz", "frac_0.2", "frac_0.3", "frac_0.5",
                              "min_nz", "two_part", "sc_ZFDRA", "ipsae_mean")]].to_csv(
    os.path.join(OUT, "zero_aware_scores.csv"), index=False)
print("\nwrote out/zero_aware_rules.csv, out/zero_aware_loto.csv, out/zero_aware_scores.csv")
