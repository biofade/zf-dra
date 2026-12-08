# -*- coding: utf-8 -*-
"""Reference implementation of support_contacts.

Run `python rim_reference.py` (optionally with a path to the interface-residue
table). It recomputes the compactness descriptor from the residue geometry and
prints the maximum absolute difference against the released column in
data/physicochem_features.csv, which is machine precision on all 238 designs.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CUT_GRAPH, TOPK_CORE = 8.0, 0.10


def z(x):
    x = np.asarray(x, float)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 0 else np.zeros_like(x)


def support_contacts(g):
    iface = g[g.in_iface.fillna(False)].reset_index(drop=True)
    ic = iface[["ca_x", "ca_y", "ca_z"]].to_numpy(float)
    ok = np.isfinite(ic).all(1)
    iface, ic = iface[ok].reset_index(drop=True), ic[ok]
    if len(iface) < 6:
        return np.nan
    geom = z(np.log1p(iface.n_contact_atoms)) + z(iface.dsasa.fillna(0))
    k = max(1, int(round(len(iface) * TOPK_CORE)))
    core = set(np.argsort(-geom)[:k].tolist())
    core_xyz = ic[sorted(core)]
    rim = [iface.n_contact_atoms.iloc[j] for j in range(len(iface))
           if j not in core and np.min(np.linalg.norm(core_xyz - ic[j], axis=1)) <= CUT_GRAPH]
    return float(np.mean(rim)) if rim else np.nan


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "INTERFACE_RESIDUES_238.parquet")
    t = pd.read_parquet(path)
    out = (t.groupby("full_name").apply(support_contacts)
           .rename("support_contacts").reset_index())
    if len(sys.argv) > 2:
        out.to_csv(sys.argv[2], index=False)
    print(out.support_contacts.describe())

    ref = pd.read_csv(os.path.join(HERE, "data", "physicochem_features.csv"))[
        ["full_name", "support_contacts"]].rename(columns={"support_contacts": "released"})
    m = out.merge(ref, on="full_name", how="inner").dropna(subset=["released"])
    diff = (m.support_contacts - m.released).abs().max()
    print(f"designs compared: {len(m)}  max |recomputed - released| = {diff:.2e}")
