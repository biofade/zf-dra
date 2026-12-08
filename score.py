# -*- coding: utf-8 -*-
"""Reproduce the sc_ZFDRA column from three component columns and a target identifier."""
import sys

import pandas as pd


def zfdra(df, target="target", t2b="t2b_q25", rim="support_contacts", fnat="fnat_min"):
    out = df.copy()
    g = out.groupby(target)
    r1 = g[t2b].transform(lambda s: s.rank(pct=True))
    r2 = g[rim].transform(lambda s: (-s).rank(pct=True))
    r3 = g[fnat].transform(lambda s: s.rank(pct=True))
    n = g[target].transform("size")
    out["sc_ZFDRA"] = 0.5 * r1 + 0.25 * r2 + 0.25 * r3 - (0.25 + 0.25 / n)
    return out


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data/COHORT_238.csv"
    d = pd.read_csv(path)
    out = zfdra(d)
    diff = (out.sc_ZFDRA - d.sc_ZFDRA).abs().max()
    print(f"max |reproduced - released| = {diff:.3e}")
