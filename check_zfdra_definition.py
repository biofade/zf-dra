# -*- coding: utf-8 -*-
"""
ZF-DRA 三个界面指标：出处核对 + 数字复现（只读随包数据，不重算上游量）

用法：python check_zfdra_definition.py
依赖：numpy / pandas / pyarrow（见 requirements.txt），纯 CPU，约 20 秒，不联网。

随包数据（data/）：
  SCORES_CANONICAL.parquet   71,550 行逐 run 分数（ipSAE 两方向 / DockQ fnat、iRMSD）
  BASELINE_SCORES.csv        每设计的 s_q25（ipsae_min 跨 run 25 分位，现役基线）
  physicochem_features.csv   support_contacts（rim 残基平均接触原子数）
  COHORT_238.csv             共同评估集：238 设计 / 9 靶 / 27 阳性，含标签 h 与三个描述量

口径：AUPRC 给两种并列处理（单序 AP 与并列平均），便于对照。
"""
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
COH = DATA / "COHORT_238.csv"
SC = DATA / "SCORES_CANONICAL.parquet"
BL = DATA / "BASELINE_SCORES.csv"
PX = DATA / "physicochem_features.csv"


def ap(y, s):
    """平均精度（AP）：与 m47_report_4scores.py L52-60 的实现一致。"""
    y = np.asarray(y, float); s = np.asarray(s, float)
    if y.sum() == 0 or len(y) < 2:
        return np.nan
    if np.std(s) < 1e-12:
        return float(y.mean())
    o = np.argsort(-s, kind="mergesort"); yy = y[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / y.sum())


def ap_tie(y, s, rng, n=400):
    """并列平均版：对并列值加 1e-9 抖动后重算，重复 n 次取平均。"""
    s = np.asarray(s, float)
    if len(s) < 2:
        return np.nan
    return float(np.mean([ap(y, s + rng.uniform(-1e-9, 1e-9, len(s))) for _ in range(n)]))


def macro(df, col, rng=None):
    cond = lambda g: g.h.sum() > 0 and len(g) >= 6  # noqa: E731
    if rng is None:
        v = [ap(g.h, g[col]) for _, g in df.groupby("target") if cond(g)]
    else:
        v = [ap_tie(g.h, g[col], rng) for _, g in df.groupby("target") if cond(g)]
    return float(np.mean(v))


def p_at_1(df, col):
    hits, n = 0, 0
    for _, g in df.groupby("target"):
        if g.h.sum() == 0 or len(g) < 6:
            continue
        n += 1
        hits += int(g.loc[g[col].idxmax(), "h"])
    return hits, n


C = pd.read_csv(COH)
S = pd.read_parquet(SC)
G = S.groupby("uuid")

print("=== 1. 逐 run 原始量 -> 跨 run 聚合：与冻结表是否一致 ===")
chk = pd.DataFrame({
    "t2b_q25": G.ipsae_target_to_binder.apply(lambda v: float(np.nanquantile(v, .25))),
    "fnat_min": G.dockq_fnat.min(),
}).join(C.set_index("uuid")[["t2b_q25", "fnat_min"]], rsuffix="_frozen")
print("  设计 %d / 靶 %d / 阳性 %d ; runs per design %d-%d"
      % (len(C), C.target.nunique(), int(C.h.sum()),
         S.groupby("uuid").size().min(), S.groupby("uuid").size().max()))
for c in ["t2b_q25", "fnat_min"]:
    print("  %-10s max|diff| = %.2e" % (c, (chk[c] - chk[c + "_frozen"]).abs().max()))

PXd = pd.read_csv(PX).drop_duplicates("full_name")
j = C.merge(PXd[["full_name", "support_contacts"]], on="full_name", how="left", suffixes=("", "_px"))
print("  support_contacts 与 physicochem_features.csv 逐值相同:",
      bool(np.allclose(j.support_contacts, j.support_contacts_px, equal_nan=True)))
print("  support_contacts 范围 %.2f-%.2f，中位 %.2f"
      % (C.support_contacts.min(), C.support_contacts.max(), C.support_contacts.median()))

B = pd.read_csv(BL, index_col=0)
C = C.merge(B[["s_q25"]], left_on="uuid", right_index=True, how="left")


def rk(col, sign):
    return sign * C[col].groupby(C.target).rank(pct=True)


z_t, z_c, z_f = rk("t2b_q25", +1), rk("support_contacts", -1), rk("fnat_min", +1)
C["ZF"] = (z_t + 0.5 * z_c + 0.5 * z_f) / 2.0
C["neg_sup"] = -C.support_contacts
print("  ZF-DRA 与冻结列 sc_ZFDRA 最大差 = %.2e" % (C.ZF - C.sc_ZFDRA).abs().max())
print("  ZF-DRA 取值范围 [%.4f, %.4f]" % (C.ZF.min(), C.ZF.max()))

print("\n=== 2. 单轴效果（macro AUPRC，9 靶）===")
print("  %-24s %10s %10s" % ("score", "单序AP", "并列平均"))
rng = np.random.default_rng(7)
for col, lab in [("s_q25", "原始 ipSAE q25 (基线)"), ("t2b_q25", "t2b_q25"),
                 ("neg_sup", "-support_contacts"), ("fnat_min", "Fnat_min"),
                 ("ZF", "ZF-DRA")]:
    print("  %-24s %10.4f %10.4f" % (lab, macro(C, col), macro(C, col, rng)))

print("\n  P@1: ZF-DRA %d/%d | s_q25 %d/%d | t2b_q25 %d/%d"
      % (*p_at_1(C, "ZF"), *p_at_1(C, "s_q25"), *p_at_1(C, "t2b_q25")))

print("\n=== 3. 逐靶 AUPRC（单序 AP）===")
rows = [{"target": t, "n": len(g), "pos": int(g.h.sum()),
         "s_q25": ap(g.h, g.s_q25), "ZF": ap(g.h, g.ZF)}
        for t, g in C.groupby("target")]
D = pd.DataFrame(rows).sort_values("target")
print(D.round(3).to_string(index=False))
print("  AUPRC 提升靶数: %d / %d" % (int((D.ZF > D.s_q25).sum()), len(D)))
