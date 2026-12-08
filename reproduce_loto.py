# -*- coding: utf-8 -*-
"""Leave-one-target-out selection over the rule space in data/RULE_SPACE_41.csv.

The CSV holds the 33 mathematically distinct rules of the original 41-entry grid;
the eight entries that duplicate another rule after weight normalisation were removed
(see Supplementary Table S22).
"""
import numpy as np
import pandas as pd

AXES = {"t2b_q25": "r_t2b", "support_contacts": "r_rim", "fnat_min": "r_fn",
        "ipSAE_mean": "r_ip", "interface_RMSD": "r_irms"}
FLIP = {"support_contacts", "interface_RMSD"}


def add_ranks(df):
    g = df.groupby("target")
    df = df.copy()
    df["r_t2b"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
    df["r_rim"] = g.support_contacts.transform(lambda s: (-s).rank(pct=True))
    df["r_fn"] = g.fnat_min.transform(lambda s: s.rank(pct=True))
    df["r_ip"] = g.ipsae_mean.transform(lambda s: s.rank(pct=True))
    df["r_irms"] = g.irms_mean.transform(lambda s: (-s).rank(pct=True))
    return df


def score(frame, axes, weights, sign):
    ws = [float(x) for x in weights.split(":")] if ":" in weights else [1.0]
    s = np.zeros(len(frame))
    for i, col in enumerate(axes.split("+")):
        v = frame[AXES[col]].values
        if col in FLIP and sign == "pos":
            v = 1 - v
        s = s + (ws[i] if i < len(ws) else 1.0) * v
    return s


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


if __name__ == "__main__":
    C = add_ranks(pd.read_csv("data/COHORT_238.csv"))
    C["h"] = C.h.astype(float)
    rules = pd.read_csv("data/RULE_SPACE_41.csv")
    out = []
    for t in sorted(C.target.unique()):
        train, test = C[C.target != t], C[C.target == t]
        best = None
        for _, r in rules.iterrows():
            tr = train.copy()
            tr["_s"] = score(tr, r["axes"], str(r["weights"]), r.get("sign", "neg"))
            v = np.mean([ap(f.h.values, f._s.values) for _, f in tr.groupby("target") if f.h.sum() > 0])
            if best is None or v > best[0]:
                best = (v, r)
        te = test.copy()
        te["_s"] = score(te, best[1]["axes"], str(best[1]["weights"]), best[1].get("sign", "neg"))
        out.append((t, best[1]["rule_id"], round(ap(te.h.values, te._s.values), 3),
                    int(te.loc[te._s.idxmax(), "h"])))
    df = pd.DataFrame(out, columns=["held_out", "rule", "test_AP", "test_first"])
    print(df.to_string(index=False))
    print("mean held-out AP:", round(df.test_AP.mean(), 3))
    print("held-out first-place heads:", int(df.test_first.sum()), "of", len(df))
