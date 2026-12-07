# -*- coding: utf-8 -*-
"""Ceiling of P@k per target: min(1, m_t / k), and its average."""
import sys

import numpy as np

sys.path.insert(0, r"F:\DSH_Galatea\Affinity_Intelligence\LIFT25_THERMODYNAMIC_PROJECTION\scripts")
import l25lib as L

C = L.load_cohort().reset_index(drop=True)
C["h"] = C.h.astype(float)

pos = C.groupby("target").h.sum().astype(int).sort_values()
print("positives per target:", pos.to_dict())
print("total positives:", int(pos.sum()), "| targets:", len(pos))

for k in [1, 2, 3, 5, 10, 20]:
    ceil = np.minimum(1.0, pos.values / k)
    print(f"  k={k:>2}: mean ceiling {ceil.mean():.3f}   min {ceil.min():.3f}   max {ceil.max():.3f}")
