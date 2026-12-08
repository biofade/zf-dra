# -*- coding: utf-8 -*-
"""Cohort counts recoverable from the deposited per-design manifest."""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
M = pd.read_csv(os.path.join(HERE, "data", "COHORT_MANIFEST_1440.csv"))
print("released", len(M), "targets", M.target.nunique())
print("with an adaptyv quantitative label", int(M.adaptyv_kd.sum()))
print("with a twist quantitative label", int(M.twist_kd.sum()))
print("with a label from either vendor", int(M.quant_label.sum()))
print("adaptyv cohort", int(M.in_adaptyv238.sum()), "targets", M[M.in_adaptyv238].target.nunique())
print("twist cohort", int(M.in_twist221.sum()), "targets", M[M.in_twist221].target.nunique())
print("both cohorts (paired subset)", int((M.in_adaptyv238 & M.in_twist221).sum()))
print("either vendor with a quantitative label", int(M.in_matched.sum()))
print(M.exclusion.value_counts().to_string())
