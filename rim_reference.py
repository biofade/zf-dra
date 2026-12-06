# -*- coding: utf-8 -*-
"""Reference implementation of support_contacts, reproducible to machine precision
against data/physicochem_features.csv when run on the interface-residue table."""
import numpy as np
import pandas as pd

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
    import sys
    t = pd.read_parquet(sys.argv[1])
    out = (t.groupby("full_name").apply(support_contacts)
           .rename("support_contacts").reset_index())
    out.to_csv("support_contacts_recomputed.csv", index=False)
    print(out.support_contacts.describe())
