# -*- coding: utf-8 -*-
"""Sensitivity of the headline AP to the construction choices, with the published rule reproduced."""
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


def macro(col):
    return round(float(np.mean([ap(g.h.values, g[col].values) for t, g in C.groupby("target")
                                if g.h.sum() > 0])), 3)


G = C.groupby("target")
C["r_t2b"] = G.t2b_q25.transform(rk)
C["r_neg"] = G.support_contacts.transform(lambda s: (-s).rank(pct=True))
C["r_pos"] = G.support_contacts.transform(rk)
C["r_fnat"] = G.fnat_min.transform(rk)
C["r_ips"] = G.ipsae_mean.transform(rk)
C["r_irms"] = G.irms_mean.transform(rk)

rows = []


def add(name, col):
    rows.append(dict(variant=name, macro_AP=macro(col)))


C["v_pub"] = (C.r_t2b + 0.5 * C.r_neg + 0.5 * C.r_fnat) / 2.0
add("published rule", "v_pub")
C["v_flip"] = (C.r_t2b + 0.5 * C.r_pos + 0.5 * C.r_fnat) / 2.0
add("compactness entered positively", "v_flip")
C["v_ip"] = (C.r_ips + 0.5 * C.r_neg + 0.5 * C.r_fnat) / 2.0
add("first axis = mean ipSAE", "v_ip")
C["v_irms"] = (C.r_irms + 0.5 * C.r_neg + 0.5 * C.r_fnat) / 2.0
add("first axis = interface RMSD", "v_irms")
C["v_two"] = (C.r_t2b + C.r_neg) / 2.0
add("two axes, no third term", "v_two")
C["v_only1"] = C.r_t2b
add("first axis alone", "v_only1")
C["v_t2b_q25"] = C.sc_s_q25
add("incumbent min-direction q25", "v_t2b_q25")

T = pd.DataFrame(rows)
print(T.to_string(index=False))
T.to_csv(os.path.join(SUP, "Table_S13_construction_sensitivity.csv"), index=False)
pd.DataFrame(T).to_csv(os.path.join(D, "TABLE_S13_construction_sensitivity.csv"), index=False)
print("saved S13")
