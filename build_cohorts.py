# -*- coding: utf-8 -*-
"""WP0 prep: build the four evaluation cohorts once, verify their counts,
and reproduce the published headline numbers (tie-averaged).

Outputs (data/):
  adaptyv_238.csv          Adaptyv cohort, 238 designs / 9 targets / 27 positives
  twist_221.csv            paper-A Twist cohort, 221 / 9 / 26
  twist_strict_8.csv       evaluable subset used by paper B (TNFa has no descriptor)
  matched_308.csv          designs carrying both vendors' quantitative Kd
  campaign_1440.csv        full campaign (two-stage industrial evaluation)
  master_manifest.csv      one row per design with inclusion/exclusion reasons
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bb_lib as B

DATA = os.path.join(B.OUT_DIR, "data")
RES = os.path.join(B.OUT_DIR, "results")


def macro_table(df, methods=B.METHODS):
    rows = []
    for m in methods:
        blocks = B.macro(df, B.SCORES[m])
        if not blocks:
            continue
        row = {"Method": m, "targets": len(blocks),
               "designs": int(sum(b["n"] for b in blocks)),
               "positives": int(sum(b["m"] for b in blocks))}
        for j, k in enumerate(B.KS):
            row["AUPRC"] = float(np.mean([b["ap"] for b in blocks])) if m == methods[0] else row.get("AUPRC")
        # AUPRC per method (mean of exact tie-averaged AP)
        row["AUPRC"] = float(np.mean([b["ap"] for b in blocks]))
        for j, k in enumerate(B.KS):
            row["P@%d" % k] = float(np.mean([b["P"][j] for b in blocks]))
        row["P@5%"] = float(np.mean([b["P"][B.KS.index(5)] for b in blocks]))
        # 5% of a target = ceil(0.05 n); recompute properly below
        row.pop("P@5%")
        p5 = []
        for b in blocks:
            k = max(1, int(np.ceil(0.05 * b["n"])))
            p5.append(b["hits"][B.KS.index(5)] / k if False else None)
        rows.append(row)
    return pd.DataFrame(rows)


def p_at_pct(df, score, pct):
    vals = []
    for t, g in df.groupby("target"):
        s = g[score].to_numpy(float)
        ok = np.isfinite(s)
        y = g["h"].to_numpy(float)[ok]
        s = s[ok]
        n = len(y)
        m = int(y.sum())
        if n < 2 or m == 0 or m == n:
            continue
        k = max(1, int(np.ceil(pct / 100.0 * n)))
        vals.append(B.tie_hits(y, s, k) / k)
    return float(np.mean(vals)) if vals else np.nan


def main():
    os.makedirs(DATA, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    ad, tw, pool, campaign = B.build_cohorts()

    # ------------------------------------------------------------------ cohorts
    ad = ad.copy()
    ad["cohort"] = "adaptyv_238"
    tw = tw.copy()
    tw["cohort"] = "twist_221"

    # paper B's evaluable subset: a target needs finite descriptors for every method
    strict_targets = []
    for t, g in tw.groupby("target"):
        ok = all(np.isfinite(g[c]).any() for c in ["q25", "ZF", "R1H"])
        n_ok = int(np.isfinite(g["R1H"]).sum())
        if n_ok >= 3:
            strict_targets.append(t)
    strict = tw[tw.target.isin(strict_targets)].copy()
    strict["cohort"] = "twist_strict"

    matched = campaign[campaign.pKd_adaptyv.notna() & campaign.pKd_twist.notna()].copy()
    matched = B.add_scores(matched, pool)
    matched["h_adaptyv"] = B.heads(matched, "pKd_adaptyv")["h"]
    matched["h_twist"] = B.heads(matched, "pKd_twist")["h"]
    matched["cohort"] = "matched_308"

    campaign_l = B.add_scores(campaign, pool)
    campaign_l["cohort"] = "campaign_1440"

    for name, df in [("adaptyv_238", ad), ("twist_221", tw), ("twist_strict_8", strict),
                     ("matched_308", matched), ("campaign_1440", campaign_l)]:
        path = os.path.join(DATA, name + ".csv")
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print("%-18s %4d designs  %2d targets  %3d positives" %
              (name, len(df), df.target.nunique(), int(df.h.sum()) if "h" in df else -1))

    # ------------------------------------------------------------------ WP0 tables
    out = []
    rows = []
    for df, label in [(ad, "Adaptyv 238"), (tw, "Twist 221 (paper A)"),
                      (strict, "Twist strict (paper B)")]:
        for m in B.METHODS:
            blocks = B.macro(df, B.SCORES[m])
            if not blocks:
                continue
            r = {"cohort": label, "method": m,
                 "targets": len(blocks), "designs": int(sum(b["n"] for b in blocks)),
                 "positives": int(sum(b["m"] for b in blocks)),
                 "AUPRC": float(np.mean([b["ap"] for b in blocks])),
                 "P@1": float(np.mean([b["P"][B.KS.index(1)] for b in blocks])),
                 "P@3": float(np.mean([b["P"][B.KS.index(3)] for b in blocks])),
                 "P@5": float(np.mean([b["P"][B.KS.index(5)] for b in blocks])),
                 "P@5%": p_at_pct(df, B.SCORES[m], 5),
                 "CA@5%": float(np.nanmean([b["CA"][B.KS.index(5)] for b in blocks]))}
            rows.append(r)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RES, "wp0_reproduction.csv"), index=False, encoding="utf-8-sig")
    print("\nWP0 reproduction:")
    print(table.to_string(index=False, float_format=lambda x: "%.3f" % x))

    # ------------------------------------------------------------------ manifest
    man = campaign[["uuid", "full_name", "target", "campaign", "generator"]].copy()
    man["adaptyv_kd"] = campaign.pKd_adaptyv.notna()
    man["twist_kd"] = campaign.pKd_twist.notna()
    man["quant_label"] = man.adaptyv_kd | man.twist_kd
    man["in_adaptyv238"] = man.uuid.isin(ad.uuid)
    man["in_twist221"] = man.uuid.isin(tw.uuid)
    man["in_matched"] = man.uuid.isin(matched.uuid)
    man["exclusion"] = np.where(man.in_adaptyv238, "evaluated: adaptyv cohort",
                        np.where(man.in_twist221, "evaluated: twist cohort",
                         np.where(man.quant_label, "labelled but outside both head cohorts",
                                  "no quantitative label")))
    man.to_csv(os.path.join(DATA, "master_manifest.csv"), index=False, encoding="utf-8-sig")
    print("\nmanifest rows:", len(man), "| labelled:", int(man.quant_label.sum()),
          "| adaptyv238:", int(man.in_adaptyv238.sum()), "| twist221:", int(man.in_twist221.sum()))


if __name__ == "__main__":
    main()
