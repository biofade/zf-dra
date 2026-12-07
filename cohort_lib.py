# -*- coding: utf-8 -*-
"""BinderRank industrial benchmark -- shared library.

Everything here is deterministic and CPU-only.  Two score families are kept apart
on purpose:

    ZF-DRA = 0.50 r(t2b_q25) + 0.25 r(-rim) + 0.25 r(Fnat_min)
    R1-H   = 0.45 r(t2b_q25) + 0.315 r(-rim) + 0.09 r(Fnat_min)
             + 0.045 r(-iRMSD) + 0.10 r(-n_HB)

Rank percentiles are computed inside the evaluation pool of each cohort, exactly
as the two manuscripts do.  Exact ties are handled by expectation over random
tie order (no arbitrary sort), see `tie_hits` and `expected_ap`.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd

BASE = r"F:\DSH_Galatea\Affinity_Intelligence"
P0 = os.path.join(BASE, "mseal45", "out", "p0")
L05 = r"D:\MSEAL_LIFT_05\data"
OUT_DIR = os.path.join(BASE, "BINDERRANK_INDUSTRIAL_BENCHMARK")

KS = [1, 2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50]
TOTAL_BUDGETS = [5, 10, 15, 20, 30, 40, 50, 60, 80, 100]
PCTS = [1, 2, 5, 10, 15, 20, 30, 40, 50]
METHODS = ["Mean ipSAE", "Mean iRMSD", "ipSAE q25", "ZF-DRA", "R1-H"]
SCORES = {"Mean ipSAE": "mean_ipSAE", "Mean iRMSD": "neg_mean_iRMSD",
          "ipSAE q25": "q25", "ZF-DRA": "ZF", "R1-H": "R1H"}
SEED = 20261203

# --------------------------------------------------------------------- data


def _agg_components():
    S = pd.read_parquet(os.path.join(P0, "SCORES_CANONICAL.parquet"))
    G = S.groupby("uuid")
    return pd.DataFrame({
        "ipsae_mean": G.ipsae_min.mean(),
        "irms_mean": G.dockq_irms.mean(),
        "t2b_q25": G.ipsae_target_to_binder.apply(lambda v: np.nanquantile(v, .25)),
        "fnat_min": G.dockq_fnat.min(),
        "n_runs": G.size(),
    }).reset_index()


def load_pool():
    """The 1,440-design campaign with descriptors, labels and both vendors' Kd."""
    M = pd.read_csv(os.path.join(P0, "MASTER_LABELS.csv"))
    AGG = _agg_components()
    PX = pd.read_csv(os.path.join(L05, "physicochem_features.csv")).drop_duplicates("full_name")
    ST = pd.read_csv(os.path.join(L05, "struct_features.csv")).drop_duplicates("full_name")
    BS = pd.read_csv(os.path.join(P0, "BASELINE_SCORES.csv"), index_col=0)
    LG = pd.read_csv(os.path.join(L05, "ledger_1440_enriched.csv"))
    F = M[["uuid", "target", "full_name", "pKd_adaptyv", "campaign", "generator",
           "design_model", "binder_length", "pKd_pooled", "exp_status"]].merge(AGG, on="uuid", how="left")
    F = F.merge(PX[["full_name", "support_contacts", "net_charge_iface", "hyd_frac_iface"]],
                on="full_name", how="left")
    F = F.merge(ST[["full_name", "n_hbond"]], on="full_name", how="left")
    F = F.merge(BS[["s_q25"]], left_on="uuid", right_index=True, how="left")
    keep = ["uuid", "adaptyv_kd_nM", "twist_kd_nM", "adaptyv_binder", "assessment_binder_call",
            "adaptyv_kd_is_apparent", "adaptyv_refit_any_dissociation_limited"]
    keep = [c for c in keep if c in LG.columns]
    F = F.merge(LG[keep], on="uuid", how="left")
    F["pKd_twist"] = np.where(F.twist_kd_nM > 0, 9.0 - np.log10(F.twist_kd_nM), np.nan)
    F.loc[~((F.pKd_twist > 2) & (F.pKd_twist < 14)), "pKd_twist"] = np.nan
    F["pKd_adaptyv"] = pd.to_numeric(F.pKd_adaptyv, errors="coerce")
    F["Kd_adaptyv_nM"] = np.where(F.pKd_adaptyv.notna(), 10.0 ** (9.0 - F.pKd_adaptyv), np.nan)
    return F


def add_scores(df, ref):
    """Percentile ranks inside `ref` (per target) -> ZF-DRA and R1-H."""
    def r(col, sign=1.0):
        s = sign * pd.to_numeric(ref[col], errors="coerce")
        return s.groupby(ref["target"]).rank(pct=True)

    t2b, rim, fnat = r("t2b_q25"), r("support_contacts", -1.0), r("fnat_min")
    irms, nhb = r("irms_mean", -1.0), r("n_hbond", -1.0)
    zf = (t2b + 0.5 * rim + 0.5 * fnat) / 2.0
    r1h = (0.45 * t2b + 0.315 * rim + 0.09 * fnat + 0.045 * irms + 0.10 * nhb)
    out = df.copy()
    # ranking columns: every score is "higher is better"; a smaller raw value gets
    # a negative sign so the metric layer never has to know the direction
    out["mean_ipSAE"] = pd.to_numeric(df["ipsae_mean"], errors="coerce")
    out["mean_iRMSD_raw"] = pd.to_numeric(df["irms_mean"], errors="coerce")
    out["neg_mean_iRMSD"] = -out["mean_iRMSD_raw"]
    out["q25"] = pd.to_numeric(df["s_q25"], errors="coerce")
    out["raw_irms"] = out["mean_iRMSD_raw"]
    out["ZF"] = zf.reindex(df.index)
    out["R1H"] = r1h.reindex(df.index)
    out["r_t2b"], out["r_rim"], out["r_fnat"] = t2b, rim, fnat
    return out


def heads(df, kd_col, min_n=6, q=0.9):
    """Top-decile head label inside each target, as in both manuscripts."""
    out = df.copy()
    out["h"] = np.nan
    for t, g in out.groupby("target"):
        m = g[kd_col].notna()
        if m.sum() >= min_n:
            cut = g.loc[m, kd_col].quantile(q)
            out.loc[g.index[m], "h"] = (g.loc[m, kd_col] >= cut).astype(float)
    return out


def build_cohorts():
    F = load_pool()
    raw_pool = F[F.pKd_adaptyv.notna()].copy()      # Adaptyv quantitative pool (308)
    pool = add_scores(raw_pool, raw_pool)

    C = pd.read_csv(os.path.join(BASE, "MSEAL31_PRF", "out", "COHORT_238.csv"))
    ad = C[["uuid", "target", "full_name", "h", "pKd_adaptyv"]].merge(
        raw_pool.drop(columns=["target", "full_name", "pKd_adaptyv"]), on="uuid", how="left")
    ad = add_scores(ad, ad)                          # ranks inside the 238 cohort

    tw = heads(pool[pool.pKd_twist.notna()].copy(), "pKd_twist")
    tw = tw[tw.h.notna()].copy()                    # paper A's Twist cohort (221/9/26)
    return ad, tw, pool, F


# ------------------------------------------------------------------ metrics


def _groups(v):
    """Indices of exact-tie groups in descending score order."""
    o = np.argsort(-np.asarray(v, float), kind="mergesort")
    vv = np.asarray(v, float)[o]
    groups, start = [], 0
    for i in range(1, len(vv)):
        if abs(vv[i] - vv[i - 1]) > 1e-9 * max(1.0, abs(vv[i]), abs(vv[i - 1])):
            groups.append(o[start:i])
            start = i
    groups.append(o[start:])
    return groups


def tie_hits(y, s, k):
    """E[hits@k] under a uniformly random order inside every exact-tie group."""
    y = np.asarray(y, float)
    n = len(y)
    if k <= 0 or n == 0:
        return 0.0
    pos_all = 0.0
    left = min(k, n)
    for g in _groups(s):
        m = float(y[g].sum())
        b = len(g)
        take = min(left, b)
        pos_all += take * m / b
        left -= take
        if left <= 0:
            break
    return pos_all


def tie_hits_curve(y, s, ks):
    return np.array([tie_hits(y, s, k) for k in ks], float)


def expected_ap(y, s):
    """Exact E[AP] when ties are broken uniformly at random (group-wise sum)."""
    y = np.asarray(y, float)
    n = len(y)
    m = y.sum()
    if m <= 0 or n == 0:
        return np.nan
    ap = 0.0
    before_pos, before_rank = 0.0, 0
    for g in _groups(s):
        b = len(g)
        mg = float(y[g].sum())
        if mg > 0:
            for step in range(1, b + 1):
                joint = mg / b + (step - 1) * (mg * (mg - 1)) / (b * (b - 1)) if b > 1 else mg
                ap += (joint + before_pos * mg / b) / (before_rank + step)
        before_pos += mg
        before_rank += b
    return ap / m


def random_ap_expected(n, m):
    """Spec 4.5 formula for the random-order AP."""
    if n < 2 or m <= 0:
        return np.nan
    h = sum(1.0 / i for i in range(1, n + 1))
    return h / n + (m - 1) * (n - h) / (n * (n - 1))


def target_block(y, s, ks):
    """All per-target quantities for one budget list."""
    y = np.asarray(y, float)
    n = len(y)
    m = int(y.sum())
    if n < 2 or m == 0 or m == n:
        return None
    base = m / n
    hits = tie_hits_curve(y, s, ks)
    ceil = np.array([min(k, m) for k in ks], float)
    rand = np.array([k * m / n for k in ks], float)
    return {
        "n": n, "m": m, "base": base, "ks": ks,
        "hits": hits, "ceil_hits": ceil, "rand_hits": rand,
        "P": hits / np.array([min(k, n) for k in ks]),
        "ceil_P": ceil / np.array([min(k, n) for k in ks]),
        "rand_P": np.full(len(ks), base),
        "EF": np.divide(hits, rand, out=np.full(len(ks), np.nan), where=rand > 0),
        "EF_ceil": np.divide(ceil, rand, out=np.full(len(ks), np.nan), where=rand > 0),
        "CA": np.divide(hits, ceil, out=np.full(len(ks), np.nan), where=ceil > 0),
        "GC": np.divide(hits - rand, ceil - rand, out=np.full(len(ks), np.nan), where=ceil > rand),
        "ap": expected_ap(y, s),
        "ap_rand_spec": random_ap_expected(n, m),
        "ap_rand_mc": np.nan,
    }


# ------------------------------------------------------- budget allocation


def balanced_alloc(ns, N):
    """Strategy A: as even as possible, remainder spread over every legal target set."""
    T = len(ns)
    base, rem = divmod(N, T)
    targets = list(range(T))

    def fill(chosen):
        k = [min(base + (1 if i in chosen else 0), ns[i]) for i in range(T)]
        # redistribute anything the small targets could not take, in label-free order
        unused = N - sum(k)
        guard = 0
        while unused > 0 and guard < 10 * T:
            guard += 1
            moved = False
            for i in range(T):
                if k[i] < ns[i]:
                    k[i] += 1
                    unused -= 1
                    moved = True
                    if unused == 0:
                        break
            if not moved:
                break
        return k

    from itertools import combinations
    combos = [fill(set(c)) for c in combinations(targets, rem)] if rem else [fill(set())]
    return combos


def proportional_alloc(ns, N):
    """Strategy B: largest-remainder apportionment on the candidate counts."""
    T = len(ns)
    total = sum(ns)
    exact = [N * n / total for n in ns]
    k = [min(int(math.floor(e)), n) for e, n in zip(exact, ns)]
    left = N - sum(k)
    order = sorted(range(T), key=lambda i: (-(exact[i] - k[i]), -ns[i], i))
    for i in order:
        if left <= 0:
            break
        if k[i] < ns[i]:
            k[i] += 1
            left -= 1
    return [k]


def hits_for_alloc(df, score, allocs, ks_or_n=None):
    """Expected hits for one score under a set of per-target allocations."""
    per_target = {}
    for t, g in df.groupby("target"):
        s = g[score].to_numpy(float)
        ok = np.isfinite(s)
        per_target[t] = (g["h"].to_numpy(float)[ok], s[ok])
    out = []
    for alloc in allocs:
        tot = 0.0
        for t, k in zip(sorted(per_target), alloc):
            if k <= 0:
                continue
            y, s = per_target[t]
            tot += tie_hits(y, s, k)
        out.append(tot)
    return float(np.mean(out)), out


# ------------------------------------------------------------- helpers


def macro(df, score, label="h"):
    rows = []
    for t, g in df.groupby("target"):
        s = g[score].to_numpy(float)
        ok = np.isfinite(s)
        y = g[label].to_numpy(float)[ok]
        s = s[ok]
        b = target_block(y, s, KS)
        if b is None:
            continue
        b["target"] = t
        rows.append(b)
    return rows


def micro(df, score, ks, label="h"):
    """Pooled hits/P/EF/CA/GC over targets with a common budget per target."""
    hits = np.zeros(len(ks)); ceil = np.zeros(len(ks)); rand = np.zeros(len(ks))
    for t, g in df.groupby("target"):
        s = g[score].to_numpy(float)
        ok = np.isfinite(s)
        y = g[label].to_numpy(float)[ok]; s = s[ok]
        b = target_block(y, s, ks)
        if b is None:
            continue
        hits += b["hits"]; ceil += b["ceil_hits"]; rand += b["rand_hits"]
    return {"hits": hits, "ceil": ceil, "rand": rand,
            "P": np.divide(hits, ks), "CA": np.divide(hits, ceil, out=np.zeros_like(hits), where=ceil > 0),
            "GC": np.divide(hits - rand, ceil - rand, out=np.full_like(hits, np.nan), where=ceil - rand > 0)}


def save_csv(df, rel):
    path = os.path.join(OUT_DIR, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path

# ------------------------------------------------- fast prepared hits


def prepare_hits(df, score):
    """Per-target (tie groups, labels) so allocations never re-sort."""
    prep = {}
    for t, g in df.groupby("target"):
        s_ = g[score].to_numpy(float)
        ok = np.isfinite(s_)
        y = g["h"].to_numpy(float)[ok]
        s_ = s_[ok]
        groups = _groups(s_) if len(s_) else []
        prep[t] = ([(np.asarray(gr), float(y[gr].sum())) for gr in groups], y)
    return prep


def hits_prepared(prep, alloc, targets):
    total = 0.0
    for t, k in zip(targets, alloc):
        if k <= 0:
            continue
        groups, y = prep[t]
        left = min(k, len(y))
        for gr, m in groups:
            b = len(gr)
            take = min(left, b)
            total += take * m / b
            left -= take
            if left <= 0:
                break
    return total


def ceiling_prepared(prep, alloc, targets):
    return sum(min(k, len(prep[t][1]) and int(prep[t][1].sum())) for t, k in zip(targets, alloc))


def random_prepared(prep, alloc, targets):
    return sum(k * (prep[t][1].mean() if len(prep[t][1]) else 0.0)
               for t, k in zip(targets, alloc))
