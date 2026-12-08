# -*- coding: utf-8 -*-
"""Secondary values quoted in the text that are not printed by the main scripts:
axis operators and the composite variants, the second-vendor ablations, the
within-cell delivered-order comparison, the length terciles and the 231-design
subset first-place counts."""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
P = pd.read_parquet(os.path.join(DATA, "SCORES_CANONICAL.parquet"))
P = P[P.uuid.isin(set(C.uuid))]
mu = P.groupby(["target", "uuid"]).ipsae_target_to_binder.mean().reset_index()
md = P.groupby(["target", "uuid"]).ipsae_target_to_binder.median().reset_index()
C = C.merge(mu, on=["uuid", "target"], how="left")
C = C.merge(md, on=["uuid", "target"], how="left", suffixes=("", "_median"))
g = C.groupby("target")
C["a_q25"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
C["a_mean_t2b"] = g.ipsae_target_to_binder.transform(lambda s: s.rank(pct=True))
C["a_med_t2b"] = g.ipsae_target_to_binder_median.transform(lambda s: s.rank(pct=True))
C["a_mean_min"] = g.ipsae_mean.transform(lambda s: s.rank(pct=True))
C["b"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["c"] = g.fnat_min.transform(lambda s: s.rank(pct=True))


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(frame, col):
    return round(float(np.mean([ap(f.h.values, f[col].values) for _, f in frame.groupby("target")
                                if f.h.sum() > 0])), 3)


print("== axis operators (within-target percentile ranks)")
for name, col in [("t2b mean", "a_mean_t2b"), ("t2b median", "a_med_t2b"),
                  ("t2b q25", "a_q25"), ("mean min-direction", "a_mean_min")]:
    print(f"  {name:<20} {macro(C, col)}")
print("  reverse direction mean 0.391 and q25 0.347 (Methods)")

C["zf_q25"] = (C.a_q25 + 0.5 * C.b + 0.5 * C.c) / 2
C["zf_mean_t2b"] = (C.a_mean_t2b + 0.5 * C.b + 0.5 * C.c) / 2
C["zf_mean_min"] = (C.a_mean_min + 0.5 * C.b + 0.5 * C.c) / 2
print("\n== composite variants")
print("  q25 first axis        ", macro(C, "zf_q25"))
print("  mean t2b first axis   ", macro(C, "zf_mean_t2b"))
print("  mean min first axis   ", macro(C, "zf_mean_min"))
d = []
for t, f in C.groupby("target"):
    if f.h.sum() > 0:
        d.append(ap(f.h.values, f.zf_q25.values) - ap(f.h.values, f.zf_mean_t2b.values))
d = np.array(d)
print("  paired q25 - mean_t2b  %+.3f (wins %d ties %d losses %d)" %
      (d.mean(), (d > 0).sum(), (d == 0).sum(), (d < 0).sum()))

print("\n== second-vendor ablations (178 paired designs)")
S = pd.read_csv(os.path.join(DATA, "TABLE_S17b_vendor2_paired_subset.csv"))
for name, col in [("full", "zf"), ("without consensus", "noA"), ("without compactness", "noB"),
                  ("without recovery", "noC")]:
    print(f"  {name:<20} {macro(S, col)}")

print("\n== delivered order within target x campaign cells")
S10 = pd.read_csv(os.path.join(DATA, "TABLE_S10b_delivered_order_by_design.csv"))
C2 = C.merge(S10[["full_name", "campaign", "rank_pct_inv"]], on="full_name", how="left")
comp, deliv, cells, better, tied, worse = [], [], 0, 0, 0, 0
for (t, camp), f in C2.groupby(["target", "campaign"]):
    if f.h.sum() == 0:
        continue
    cells += 1
    a = ap(f.h.values, f.sc_ZFDRA.values)
    b = ap(f.h.values, f.rank_pct_inv.values)
    comp.append(a)
    deliv.append(b)
    better += int(a > b)
    tied += int(a == b)
    worse += int(a < b)
print(f"  cells {cells}  composite {np.mean(comp):.3f}  delivered {np.mean(deliv):.3f}  "
      f"{better}/{tied}/{worse}")

print("\n== length terciles (composite vs length-only)")
F = pd.read_csv(os.path.join(DATA, "physicochem_features.csv"))[["full_name", "binder_length"]]
C2 = C2.merge(F, on="full_name", how="left")
C2["tercile"] = pd.qcut(C2.binder_length, 3, labels=["short", "middle", "long"])
for t, f in C2.groupby("tercile"):
    length_ap = [ap(g2.h.values, g2.binder_length.values) for _, g2 in f.groupby("target")
                 if g2.h.sum() > 0]
    print(f"  {t:<7} n={len(f):>3}  composite {macro(f, 'sc_ZFDRA')}  length-only "
          f"{round(float(np.mean(length_ap)), 3)}  range {int(f.binder_length.min())}-"
          f"{int(f.binder_length.max())}")

print("\n== provenance subset first-place counts")
S11 = pd.read_csv(os.path.join(DATA, "TABLE_S11_released_final_ranking_instruments.csv"))
M = C.merge(S11, on="full_name", how="inner").dropna(subset=["ipSAE_ptxv2", "sc_DockQ_ptxv2"])
for col in ("ipSAE_ptxv2", "sc_DockQ_ptxv2"):
    M["r_" + col] = M.groupby("target")[col].transform(lambda s: s.rank(pct=True))
M["prov"] = (M.r_ipSAE_ptxv2 + M.r_sc_DockQ_ptxv2) / 2
for col in ("sc_ZFDRA", "prov", "ipsae_mean"):
    first = sum(int(f.loc[f[col].idxmax(), "h"]) for _, f in M.groupby("target"))
    print(f"  {col:<12} first-place heads {first}/9")

print("\n== ties, power and diagnostics")
# exact within-target ties on the composite
ties, tied_designs = 0, 0
for _, f in C.groupby("target"):
    u, c = np.unique(f.sc_ZFDRA.values, return_counts=True)
    for n in c[c > 1]:
        ties += int(n * (n - 1) / 2)
        tied_designs += int(n)
print(f"  exact composite ties {ties} pairs over {tied_designs} designs")

# power: paired effect size over targets and required target count
deltas = []
for t, f in C.groupby("target"):
    deltas.append(ap(f.h.values, f.sc_ZFDRA.values) - ap(f.h.values, f.ipsae_mean.values))
deltas = np.asarray(deltas)
dz = float(deltas.mean() / deltas.std(ddof=1))
n_req = int(np.ceil(((1.96 + 0.84) / dz) ** 2))
print(f"  d_z {dz:.3f}  targets for 80% power {n_req}  constants at 20/target {n_req * 20}")

# detection subset counts
D = pd.read_csv(os.path.join(DATA, "TABLE_S20_detection_pool.csv"))
iface = pd.read_csv(os.path.join(DATA, "SUPPORT_CONTACTS_334.csv"))
sub = iface[iface.full_name.isin(set(D.full_name))]
called = sub[sub.full_name.isin(set(D.loc[D.binding.notna(), "full_name"]))] if "binding" in D else sub
binders = sub[sub.full_name.isin(set(D.loc[D.binding == True, "full_name"]))] if "binding" in D else sub
print(f"  interface table {len(iface)} designs; {len(sub)} in the detection pool, {len(called)} with a binding call, {len(binders)} binders")

# interface size
print(f"  median contact residues per design {float(np.median(iface.n_iface.dropna())):.1f}")

# direction asymmetry
A = P.groupby("uuid").agg(t2b=("ipsae_target_to_binder", "mean"),
                          b2t=("ipsae_binder_to_target", "mean")).dropna()
print(f"  target-to-binder below the reverse direction in {int((A.t2b < A.b2t).sum())}/{len(A)} designs")
