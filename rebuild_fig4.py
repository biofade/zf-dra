# -*- coding: utf-8 -*-
"""R15b: redraw Figure 4 at 16.5 cm with legible lettering, swap it in, and fix its script path."""
import os
import shutil
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER"
PKG = os.path.join(BASE, "SUBMISSION_PACKAGE")
D = os.path.join(PKG, "04_code_and_data", "data")
CODE = os.path.join(PKG, "04_code_and_data")
MAN = os.path.join(PKG, "01_manuscript", "ZF-DRA_Manuscript.docx")

C = pd.read_csv(os.path.join(D, "COHORT_238.csv"))
W = pd.read_csv(os.path.join(D, "TABLE_S17b_vendor2_paired_subset.csv"))
for df in (C, W):
    df["h"] = df.h.astype(float)


def hits(df, col, N):
    T = sorted(df.target.unique())
    per = N / len(T)
    tot = 0.0
    for t in T:
        s = df[df.target == t].copy()
        s["_s"] = s[col].values
        s = s.sort_values("_s", ascending=False)
        k = min(len(s), per)
        lo = int(np.floor(k))
        tot += s.h.values[:lo].sum() + ((k - lo) * s.h.values[lo] if lo < len(s) else 0)
    return tot


Ns = np.arange(1, 46)
fig, ax = plt.subplots(figsize=(6.5, 3.0))
for df, style, label in [(C, "-", "first vendor"), (W, "--", "second vendor, paired")]:
    ax.plot(Ns, [hits(df, "zf" if "zf" in df.columns else "sc_ZFDRA", N) for N in Ns], style,
            color="#D55E00", lw=1.6, label=f"composite, {label}")
    ax.plot(Ns, [hits(df, "ipsae_mean", N) for N in Ns], style, color="#0072B2", lw=1.2,
            label=f"mean ipSAE, {label}")
ax.set_xlabel("Total budget N (designs, split equally)", fontsize=7)
ax.set_ylabel("Expected head hits", fontsize=7)
ax.set_title("Hits against total budget, both cohorts", loc="left", fontsize=7.5)
ax.legend(fontsize=6, frameon=False, ncol=2)
ax.tick_params(labelsize=6.5)
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
fig.savefig(os.path.join(BASE, "Fig4_v3.png"), dpi=400)
print("Fig4_v3.png written")

swap = {"word/media/image5.png": os.path.join(BASE, "Fig4_v3.png")}
tmp = MAN + ".tmp"
with zipfile.ZipFile(MAN) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for it in zin.infolist():
        src = swap.get(it.filename)
        zout.writestr(it, open(src, "rb").read() if src else zin.read(it.filename))
shutil.move(tmp, MAN)
print("Figure 4 swapped")

# script: write next to itself
p = os.path.join(CODE, "rebuild_fig4.py")
s = open(p, encoding="utf-8").read()
s = s.replace('os.path.dirname(os.path.dirname(os.path.abspath(__file__)))',
              'os.path.dirname(os.path.abspath(__file__))')
s = s.replace("Fig4_rebuilt.png", "figure4.png").replace("Fig4_rebuilt.svg", "figure4.svg")
open(p, "w", encoding="utf-8").write(s)
print("rebuild_fig4.py writes figure4.png next to itself")
