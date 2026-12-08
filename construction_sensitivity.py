# -*- coding: utf-8 -*-
"""Construction ladder and sign flip (Supplementary Table S13).

Reads data/COHORT_238.csv and prints the macro AP of each construction variant.
"""
import os

import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def rank_within_target(series, frame):
    return series.groupby(frame["target"]).rank(pct=True)


def average_precision(y, s):
    order = np.argsort(-np.asarray(s, float), kind="stable")
    hits = np.asarray(y, float)[order]
    tp = np.cumsum(hits)
    return float(((tp / np.arange(1, len(hits) + 1)) * hits).sum() / hits.sum())


def macro(frame, column):
    vals = [average_precision(g.h.values, g[column].values)
            for _, g in frame.groupby("target") if g.h.sum() > 0]
    return float(np.mean(vals))


def main():
    c = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
    c["h"] = c.h.astype(float)
    c["r_t2b"] = rank_within_target(c.t2b_q25, c)
    c["r_neg"] = rank_within_target(-c.support_contacts, c)
    c["r_pos"] = rank_within_target(c.support_contacts, c)
    c["r_fnat"] = rank_within_target(c.fnat_min, c)
    c["r_ips"] = rank_within_target(c.ipsae_mean, c)
    c["r_irms"] = rank_within_target(-c.irms_mean, c)

    variants = {
        "published rule": (c.r_t2b + 0.5 * c.r_neg + 0.5 * c.r_fnat) / 2.0,
        "compactness entered positively": (c.r_t2b + 0.5 * c.r_pos + 0.5 * c.r_fnat) / 2.0,
        "first axis = mean ipSAE": (c.r_ips + 0.5 * c.r_neg + 0.5 * c.r_fnat) / 2.0,
        "first axis = interface RMSD (negated)": (c.r_irms + 0.5 * c.r_neg + 0.5 * c.r_fnat) / 2.0,
        "two axes, no third term": (c.r_t2b + 0.5 * c.r_neg) / 1.5,
        "first axis alone": c.r_t2b,
        "incumbent min-direction q25": c.sc_s_q25,
    }
    rows = []
    for name, score in variants.items():
        c["_s"] = score
        rows.append(dict(variant=name, macro_AP=round(macro(c, "_s"), 3)))
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
