# -*- coding: utf-8 -*-
"""audit_report.py - run the eight-check audit protocol on any score table.

Input: a CSV with one row per design and, at minimum, a design id, a target
label, a score, and either a binary head label or a continuous measured value
from which heads are derived (top decile within target).

The tool reports each check of the protocol, with PASS / WARN / NA and the
numbers behind it, and can emit a JSON version for downstream use.

Usage
-----
python audit_report.py --input scores.csv --id design_id --target target \
    --score my_score --head head
python audit_report.py --input scores.csv --id design_id --target target \
    --score my_score --label pKd --baseline ipsae_mean --json report.json

Checks
------
1  endpoint and ranking      within-target macro AP, pooled AP, heads per target
2  attainable ceiling        expected precision at fixed k, given the head counts
3  budget in assays          hits, P@k and enrichment factor at 1, 10% and 20%
4  provenance baseline       paired delta against a supplied baseline score
5  paired inference          target-level bootstrap, sign test, exact sign flip,
                             Holm across the supplied baselines
6  negative controls         optional external table with the same columns
7  weight perturbation       optional, for a weighted composite
8  leave-one-target-out      optional re-selection over a component grid

The tool never uses position-based information other than the score; ties are
broken by the input row order (stable sort), as in the manuscript.
"""
import argparse
import itertools
import json
import math
import os
from math import comb

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- primitives
def average_precision(y, s):
    """Average precision of a binary label vector under a score (stable sort)."""
    order = np.argsort(-np.asarray(s, float), kind="stable")
    hits = np.asarray(y, float)[order]
    if hits.sum() == 0:
        return np.nan
    tp = np.cumsum(hits)
    return float(((tp / np.arange(1, len(hits) + 1)) * hits).sum() / hits.sum())


def per_target_ap(df, score_col):
    return np.array([average_precision(g["is_head"].values, g[score_col].values)
                     for _, g in df.groupby("target") if g["is_head"].sum() > 0])


def macro_ap(df, score_col):
    vals = per_target_ap(df, score_col)
    return float(np.mean(vals)) if len(vals) else np.nan, vals


def pooled_ap(df, score_col):
    return average_precision(df["is_head"].values, df[score_col].values)


def expected_random_ap(n, h):
    """Exact expected average precision of a random ordering (Bestgen 2015)."""
    if h <= 0 or h >= n:
        return float("nan")
    tot = 0.0
    for j in range(1, h + 1):
        for p in range(j, n - h + j + 1):
            tot += (j / p) * math.comb(p - 1, j - 1) * math.comb(n - p, h - j) / math.comb(n, h)
    return tot / h


def bootstrap_ci(d, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    boot = [rng.choice(d, size=len(d), replace=True).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(lo), float(hi)


def sign_test(d):
    wins = int((d > 0).sum())
    losses = int((d < 0).sum())
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return float(min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n))


def exact_sign_flip(d):
    """Two-sided exact sign-flip p over the observed target-level differences."""
    obs = abs(np.mean(d))
    n = len(d)
    if n > 18:
        return np.nan
    cnt = 0
    for signs in itertools.product([-1, 1], repeat=n):
        if abs(np.mean(d * np.asarray(signs))) >= obs - 1e-12:
            cnt += 1
    return cnt / 2 ** n


def holm(pvals):
    order = np.argsort(pvals)
    out = np.empty(len(pvals))
    prev = 0.0
    for rank, idx in enumerate(order):
        prev = max(prev, (len(pvals) - rank) * pvals[idx])
        out[idx] = min(1.0, prev)
    return out


def exact_permutation_single_target(head, score):
    """Exact p for a single target: enumerate head placements, compare AP."""
    y = np.asarray(head, int)
    h, n = int(y.sum()), len(y)
    if h == 0 or h == n or comb(n, h) > 2_000_000:
        return np.nan, np.nan
    obs = average_precision(y, score)
    # AP of a placement given sorted 0-based head positions equals
    # mean_j (j+1)/(pos_j+1); compute the count of placements reaching obs.
    cnt = 0
    for pos in itertools.combinations(range(n), h):
        ap = np.mean([(j + 1) / (p + 1) for j, p in enumerate(pos)])
        if ap >= obs - 1e-12:
            cnt += 1
    return obs, cnt / comb(n, h)


# ---------------------------------------------------------------- loading
def load_table(path, id_col, target_col, score_col, head_col=None, label_col=None,
               decile=0.1, head_ties=False):
    df = pd.read_csv(path)
    missing = [c for c in (id_col, target_col, score_col) if c not in df.columns]
    if missing:
        raise SystemExit(f"missing columns in {path}: {missing}")
    out = pd.DataFrame({
        "design_id": df[id_col].astype(str),
        "target": df[target_col].astype(str),
        "score": pd.to_numeric(df[score_col], errors="coerce"),
    })
    if head_col:
        out["is_head"] = pd.to_numeric(df[head_col], errors="coerce").fillna(0).astype(int)
    elif label_col:
        lab = pd.to_numeric(df[label_col], errors="coerce")
        out["label"] = lab
        heads = []
        for t, g in out.groupby("target"):
            k = max(1, int(math.ceil(decile * len(g))))
            order = np.argsort(-g.label.values, kind="stable")
            h = np.zeros(len(g), int)
            h[order[:k]] = 1
            if head_ties:
                cutoff = g.label.values[order[min(k, len(g)) - 1]]
                h = (g.label.values >= cutoff).astype(int)
            heads.append(pd.Series(h, index=g.index))
        out["is_head"] = pd.concat(heads).sort_index().astype(int)
    else:
        raise SystemExit("provide --head or --label")
    out = out.dropna(subset=["score", "is_head"]).reset_index(drop=True)
    if out.empty:
        raise SystemExit("no usable rows")
    return out


# ---------------------------------------------------------------- checks
def check1(df):
    m, vals = macro_ap(df, "score")
    pooled = pooled_ap(df, "score")
    rows = df.groupby("target").agg(designs=("design_id", "size"), heads=("is_head", "sum"))
    rows["ap"] = [average_precision(g["is_head"].values, g.score.values)
                  for _, g in df.groupby("target")]
    return {"macro_ap": m, "pooled_ap": pooled, "targets": int(df.target.nunique()),
            "designs": int(len(df)), "heads": int(df["is_head"].sum()),
            "per_target": rows.reset_index().to_dict("records")}


def ceiling_table(df, ks):
    rows = []
    for k in ks:
        prec = []
        for _, g in df.groupby("target"):
            n, h = len(g), int(g["is_head"].sum())
            prec.append(min(k, h) / min(k, n))
        rows.append({"k": k, "attainable_precision": float(np.mean(prec))})
    return rows


def random_ap_macro(df):
    """Macro expected AP of a random ordering, exact per target."""
    vals = [expected_random_ap(len(g), int(g["is_head"].sum())) for _, g in df.groupby("target")]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.mean(vals)) if vals else float("nan")


def budget_table(df, fractions):
    out = []
    for frac in fractions:
        hits = ktot = 0
        per_target_p = []
        for _, g in df.groupby("target"):
            n = len(g)
            k = 1 if frac == 1 else max(1, int(round(frac * n)))
            k = min(k, n)
            top = g.sort_values("score", ascending=False, kind="stable").head(k)
            h = int(top["is_head"].sum())
            hits += h
            ktot += k
            per_target_p.append(h / k)
        prevalence = float(df.groupby("target")["is_head"].mean().mean())
        p_at_k = float(np.mean(per_target_p))
        out.append({"budget": ("1 per target" if frac == 1 else f"{frac:.0%} per target"),
                    "assays": int(ktot), "hits": int(hits), "p_at_k": p_at_k,
                    "random_hits": prevalence * ktot,
                    "ef": (p_at_k / prevalence) if prevalence else np.nan})
    return out, float(df.groupby("target")["is_head"].mean().mean())


def paired_against(df, baseline):
    """Paired per-target differences: score vs a baseline column."""
    rows = []
    for t, g in df.groupby("target"):
        if g["is_head"].sum() == 0:
            continue
        rows.append((average_precision(g["is_head"].values, g.score.values),
                     average_precision(g["is_head"].values, g[baseline].values)))
    if not rows:
        return None
    a, b = zip(*rows)
    d = np.array(a) - np.array(b)
    m = float(d.mean())
    lo, hi = bootstrap_ci(d)
    wins, ties, losses = int((d > 0).sum()), int((d == 0).sum()), int((d < 0).sum())
    esf = exact_sign_flip(d)
    return {"baseline": baseline, "mean_delta": m, "ci_low": lo, "ci_high": hi,
            "wins": wins, "ties": ties, "losses": losses,
            "sign_p": sign_test(d), "exact_sign_flip_p": esf, "n_targets": len(d)}


def control_check(df, control):
    m, _ = macro_ap(control, "score")
    prevalence = float(control.groupby("target")["is_head"].mean().mean())
    return {"macro_ap": m, "prevalence": prevalence, "designs": int(len(control)),
            "targets": int(control.target.nunique())}


def perturb(df, components, weights, signs, factor=2.0):
    """Perturb one weight at a time and report the macro AP range."""
    base = np.zeros(len(df))
    for col, w, s in zip(components, weights, signs):
        base += w * s * df["r_" + col].values
    df = df.copy()
    df["_base"] = base
    vals = [macro_ap(df, "_base")[0]]
    for i in range(len(components)):
        w = list(weights)
        w[i] *= factor
        col = np.zeros(len(df))
        for c, wi, s in zip(components, w, signs):
            col += wi * s * df["r_" + c].values
        df["_p"] = col
        vals.append(macro_ap(df, "_p")[0])
        w = list(weights)
        w[i] /= factor
        col = np.zeros(len(df))
        for c, wi, s in zip(components, w, signs):
            col += wi * s * df["r_" + c].values
        df["_p"] = col
        vals.append(macro_ap(df, "_p")[0])
    return {"min": float(np.min(vals)), "max": float(np.max(vals)), "base": float(vals[0])}


def loto(df, components, signs, weight_grid, sign_grid):
    """Leave-one-target-out re-selection over a component grid."""
    df = df.copy()
    for col in components:
        df["r_" + col] = df.groupby("target")[col].transform(lambda s: s.rank(pct=True))
    rules = []
    for w in weight_grid:
        for sg in sign_grid:
            rules.append((w, sg))
    folds = []
    for hold in sorted(df.target.unique()):
        train = df[df.target != hold]
        best, best_ap = None, -np.inf
        for w, sg in rules:
            s = np.zeros(len(df))
            for col, wi, si in zip(components, w, sg):
                s += wi * si * df["r_" + col].values
            df["_s"] = s
            tr = df[df.target != hold]
            ap = macro_ap(tr, "_s")[0]
            if ap > best_ap:
                best_ap, best = ap, (w, sg)
        w, sg = best
        s = np.zeros(len(df))
        for col, wi, si in zip(components, w, sg):
            s += wi * si * df["r_" + col].values
        df["_s"] = s
        te = df[df.target == hold]
        folds.append({"held_out": hold, "rule": f"{w}{sg}",
                      "test_ap": float(average_precision(te["is_head"].values, te._s.values)),
                      "first_is_head": int(te.loc[te._s.idxmax(), "is_head"])})
    return {"mean": float(np.mean([f["test_ap"] for f in folds])),
            "firsts": int(np.sum([f["first_is_head"] for f in folds])), "folds": folds}


# ---------------------------------------------------------------- main
def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--input", required=True)
    ap_.add_argument("--id", default="design_id")
    ap_.add_argument("--target", default="target")
    ap_.add_argument("--score", required=True)
    ap_.add_argument("--head")
    ap_.add_argument("--label")
    ap_.add_argument("--decile", type=float, default=0.1)
    ap_.add_argument("--baseline", default="")
    ap_.add_argument("--control", default="")
    ap_.add_argument("--components", default="")
    ap_.add_argument("--weights", default="")
    ap_.add_argument("--signs", default="")
    ap_.add_argument("--loto", action="store_true")
    ap_.add_argument("--min-per-target", type=int, default=0)
    ap_.add_argument("--score-sign", type=int, default=1, choices=[-1, 1])
    ap_.add_argument("--head-ties", action="store_true")
    ap_.add_argument("--json", default="")
    args = ap_.parse_args()

    df = load_table(args.input, args.id, args.target, args.score, args.head, args.label,
                    args.decile, args.head_ties)
    df["score"] = df["score"] * args.score_sign
    if args.min_per_target:
        keep = df.groupby("target").design_id.transform("size") >= args.min_per_target
        df = df[keep].reset_index(drop=True)

    # components / weights are optional columns to build a composite score
    if args.components:
        comps = [c.strip() for c in args.components.split(",") if c.strip()]
        w = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(comps)
        sg = [float(x) for x in args.signs.split(",")] if args.signs else [1.0] * len(comps)
        raw = pd.read_csv(args.input)[[args.id] + comps].rename(columns={args.id: "design_id"})
        raw["design_id"] = raw["design_id"].astype(str)
        for c in comps:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")
        df = df.merge(raw, on="design_id", how="left").dropna(subset=comps).reset_index(drop=True)
        for c in comps:
            df["r_" + c] = df.groupby("target")[c].transform(lambda s: s.rank(pct=True))
        total = sum(abs(wi) for wi in w) or 1.0
        df["_composite"] = sum(wi * s * df["r_" + c].values
                               for c, wi, s in zip(comps, w, sg)) / total
        score_col = "_composite"
    else:
        comps, w, sg = [], [], []
        score_col = "score"

    baselines_requested = [b.strip() for b in args.baseline.split(",") if b.strip()]
    if baselines_requested:
        raw = pd.read_csv(args.input)[[args.id] + baselines_requested].rename(
            columns={args.id: "design_id"})
        raw["design_id"] = raw["design_id"].astype(str)
        for c in baselines_requested:
            raw[c] = pd.to_numeric(raw[c], errors="coerce")
        df = df.merge(raw, on="design_id", how="left")

    report = {"input": os.path.basename(args.input), "score": args.score}
    report["check1"] = check1(df.assign(score=df[score_col]))
    report["check2"] = ceiling_table(df.assign(score=df[score_col]), [1, 2, 3, 5, 10, 20])
    report["random_ap_macro"] = random_ap_macro(df.assign(score=df[score_col]))
    budget, prevalence = budget_table(df.assign(score=df[score_col]), [1, 0.1, 0.2])
    report["check3"] = {"rows": budget, "prevalence": prevalence}
    baselines = baselines_requested
    paired = []
    for b in baselines:
        if b in df.columns:
            r = paired_against(df.assign(score=df[score_col]), b)
            if r:
                paired.append(r)
    if paired:
        ps = np.array([r["exact_sign_flip_p"] for r in paired], float)
        if np.all(np.isfinite(ps)):
            hs = holm(ps)
            for r, h in zip(paired, hs):
                r["holm"] = float(h)
        report["check4"] = paired
        report["check5"] = {"family": len(paired),
                            "holm_applied": bool(np.all(np.isfinite(ps)))}
    else:
        report["check4"] = None
        report["check5"] = None
    if args.control:
        ctrl = load_table(args.control, args.id, args.target, args.score, args.head, args.label,
                          args.decile, args.head_ties)
        ctrl["score"] = ctrl["score"] * args.score_sign
        report["check6"] = control_check(df.assign(score=df[score_col]), ctrl)
    else:
        report["check6"] = None
    report["check7"] = (perturb(df, comps, w, sg) if comps else None)
    if args.loto and comps:
        report["check8"] = loto(df, comps, sg, weight_grid=[(2, 1, 1), (1, 1, 1), (1, 1, 0)],
                                sign_grid=[(1, -1, 1), (1, 1, 1)])
    else:
        report["check8"] = None

    # single-target exact permutation (e.g. a small campaign)
    if df.target.nunique() == 1 and df["is_head"].nunique() == 2:
        obs, p = exact_permutation_single_target(df["is_head"].values, df[score_col].values)
        report["single_target_exact"] = {"ap": obs, "p": p}

    # ---------------- statuses: PASS / WARN / NA
    n_targets = int(df.target.nunique())
    n_heads = int(df["is_head"].sum())
    statuses = {}
    statuses[1] = "PASS" if (n_targets >= 5 and n_heads >= 10) else (
        "WARN" if n_targets >= 2 and n_heads >= 2 else "NA")
    statuses[2] = "PASS" if n_targets >= 1 and n_heads >= 1 else "WARN"
    statuses[3] = "PASS" if n_targets >= 2 else "WARN"
    statuses[4] = "NA" if not report["check4"] else ("PASS" if n_targets >= 5 else "WARN")
    statuses[5] = statuses[4]
    statuses[6] = "NA" if not report["check6"] else "PASS"
    statuses[7] = "NA" if not report["check7"] else "PASS"
    statuses[8] = "NA" if not report["check8"] else "PASS"
    report["statuses"] = statuses

    # ---------------- print
    def status(x):
        return statuses.get(x, "NA")

    c1 = report["check1"]
    print(f"input: {report['input']} | score: {args.score}")
    print(f"designs {c1['designs']} | targets {c1['targets']} | heads {c1['heads']}")
    print(f"\nCHECK 1  endpoint and ranking  [{status(1)}]")
    print(f"  within-target macro AP {c1['macro_ap']:.3f} | pooled AP {c1['pooled_ap']:.3f}")
    for r in c1["per_target"]:
        print(f"    {r['target']:<14} n={r['designs']:>3} heads={r['heads']:>2} AP={r['ap']:.3f}")
    print(f"\nCHECK 2  attainable ceiling  [{status(2)}]  (expected random AP {report["random_ap_macro"]:.4f})")
    for r in report["check2"]:
        print(f"  k={r['k']:<3} attainable precision {r['attainable_precision']:.3f}")
    print(f"\nCHECK 3  budget in assays  [{status(3)}]  (prevalence {prevalence:.4f})")
    for r in report["check3"]["rows"]:
        print(f"  {r['budget']:<16} assays {r['assays']:>3} hits {r['hits']:>3} "
              f"P@k {r['p_at_k']:.3f} random {r['random_hits']:.2f} EF {r['ef']:.2f}")
    if report["check4"]:
        print(f"\nCHECK 4/5  provenance baseline and paired inference  [{status(4)}]")
        for r in report["check4"]:
            holm_s = f" holm {r['holm']:.3f}" if "holm" in r else ""
            print(f"  vs {r['baseline']:<18} {r['mean_delta']:+.3f} "
                  f"[{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
                  f"{r['wins']}/{r['ties']}/{r['losses']} sign p {r['sign_p']:.3f} "
                  f"exact p {_fmt(r['exact_sign_flip_p'])}{holm_s}")
    else:
        print("\nCHECK 4/5  provenance baseline and paired inference  [NA]")
    print(f"\nCHECK 6  negative controls  [{status(6)}]")
    if report["check6"]:
        r = report["check6"]
        print(f"  control macro AP {r['macro_ap']:.3f} against random {r['prevalence']:.4f} "
              f"({r['designs']} designs / {r['targets']} targets)")
    print(f"\nCHECK 7  weight perturbation  [{status(7)}]")
    if report["check7"]:
        r = report["check7"]
        print(f"  base {r['base']:.3f} | range over 2x weight changes {r['min']:.3f}-{r['max']:.3f}")
    print(f"\nCHECK 8  leave-one-target-out re-selection  [{status(8)}]")
    if report["check8"]:
        r = report["check8"]
        print(f"  held-out macro AP {r['mean']:.3f} | first-place heads {r['firsts']}/{len(r['folds'])}")
        for f in r["folds"]:
            print(f"    {f['held_out']:<14} AP {f['test_ap']:.3f} first-is-head {f['first_is_head']}")
    if "single_target_exact" in report:
        r = report["single_target_exact"]
        print(f"\nSINGLE-TARGET exact permutation: AP {r['ap']:.3f}, p {_fmt(r['p'])}")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, default=float)
        print(f"\njson written to {args.json}")


def _fmt(x):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.4f}"


if __name__ == "__main__":
    main()
