# -*- coding: utf-8 -*-
"""Reproduce the cohort ladder of Table 4 from the deposited manifest.

Rows one to six are read from the shipped files; the assay and QC rows are
quoted from the public release (Anthropic/claude-protein-binder-design), whose
adaptyv/results table is cited but not redistributed. Table S24 records which
row is recomputed and which is quoted.
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

M = pd.read_csv(os.path.join(DATA, "COHORT_MANIFEST_1440.csv"))
T = pd.read_csv(os.path.join(DATA, "TABLE_S17b_vendor2_paired_subset.csv"))

lab = M[M.adaptyv_kd.fillna(False)]
adaptyv = M[M.in_adaptyv238.fillna(False)]
twist = M[M.in_twist221.fillna(False)]

rows = [
    ("released designs", len(M), M.target.nunique(), "manifest"),
    ("adaptyv quantitative label", len(lab), lab.target.nunique(), "manifest adaptyv_kd"),
    ("adaptyv head cohort", len(adaptyv), adaptyv.target.nunique(), "manifest in_adaptyv238"),
    ("second-vendor cohort", len(twist), twist.target.nunique(), "manifest in_twist221"),
    ("paired subset", len(T), T.target.nunique(), "TABLE_S17b rows"),
]
print(pd.DataFrame(rows, columns=["stage", "designs", "targets", "source"]).to_string(index=False))

# consistency checks used by the caption
assert len(M) == 1440 and M.target.nunique() == 16
assert len(lab) == 308 and len(adaptyv) == 238 and len(twist) == 221 and len(T) == 178
outside = lab[~lab.in_adaptyv238.fillna(False)]
assert len(outside) == 70
print("\nlabelled but outside the adaptyv cohort:", len(outside),
      "| assigned to the second-vendor cohort:", int(outside.in_twist221.sum()),
      "| outside both:", int((~outside.in_twist221.fillna(False)).sum()))
print("release-quoted rows (not redistributed): 1,333 assayed / 1,308 non-control / "
      "1,242 binding call / 337 binding-positive")
