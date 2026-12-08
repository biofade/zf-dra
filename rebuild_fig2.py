# -*- coding: utf-8 -*-
"""Figure 2: the three measurement-layer findings (zero collapse, variance
decomposition and cross-model head overlap, task decoupling)."""
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")

C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))
C["h"] = C.h.astype(float)
S3 = pd.read_csv(os.path.join(DATA, "TABLE_S3_predictor_collapse.csv"))
V = pd.read_csv(os.path.join(DATA, "VARIANCE_DECOMPOSITION.csv"))

fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.2))
plt.rcParams.update({"font.size": 6.5})

# ---------------------------------------------------------------- a: zero collapse
z = S3[S3.architecture != "all"].sort_values("zero_ipsae_pct")
ax = axes[0, 0]
ax.barh(z.architecture, z.zero_ipsae_pct, color="#0072B2", height=0.68)
ax.axvline(19.3, color="#D55E00", ls="--", lw=1.0)
ax.text(19.9, -0.55, "all runs 19.3%", color="#D55E00", fontsize=5.8)
ax.set_xlabel("runs with ipSAE = 0 (%)", fontsize=6.5)
ax.set_xlim(0, 52)
ax.tick_params(labelsize=5.8)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("a  Zero-collapse is a measurement", loc="left", fontsize=7.5, fontweight="bold")
ax.text(0.98, 0.50, "dropping zeros:\nAP 0.445 \u2192 0.316\n7 of 27 top-of-list designs",
        transform=ax.transAxes, ha="right", va="center", fontsize=5.6,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.7", lw=0.5))

# ---------------------------------------------------------------- b: run variance share
v = V.sort_values("within_share")
ax = axes[0, 1]
ax.barh(v.model, v.within_share * 100, color="#009E73", height=0.68)
med = float(V.within_share.median()) * 100
ax.axvline(med, color="#D55E00", ls="--", lw=1.0)
ax.text(med + 0.6, -0.55, f"median {med:.1f}%", color="#D55E00", fontsize=5.8)
ax.set_xlabel("within-target variance share (%)", fontsize=6.5)
ax.set_xlim(0, 58)
ax.tick_params(labelsize=5.8)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("b  Run-to-run scatter within a target", loc="left", fontsize=7.5, fontweight="bold")

# ---------------------------------------------------------------- c: cross-model Jaccard
P = pd.read_parquet(os.path.join(DATA, "SCORES_CANONICAL.parquet"))
name = C.set_index("uuid")["full_name"].to_dict()
P["full_name"] = P["uuid"].map(name)
P = P.dropna(subset=["full_name"])
tgt = C.set_index("full_name")["target"].to_dict()
heads = {}
for m, f in P.groupby("cofolding_model"):
    dm = f.groupby("full_name")["ipsae_min"].mean()
    d = pd.DataFrame({"s": dm})
    d["target"] = d.index.map(tgt)
    sel = []
    for t, x in d.dropna(subset=["target"]).groupby("target"):
        k = max(1, int(np.ceil(0.1 * len(x))))
        sel += list(x.nlargest(k, "s").index)
    heads[m] = set(sel)
models = sorted(heads)
M = np.eye(len(models))
for i, a in enumerate(models):
    for j, b in enumerate(models):
        if i < j:
            M[i, j] = M[j, i] = len(heads[a] & heads[b]) / len(heads[a] | heads[b])
ax = axes[1, 0]
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(models)))
ax.set_xticklabels(models, rotation=90, fontsize=5.2)
ax.set_yticks(range(len(models)))
ax.set_yticklabels(models, fontsize=5.2)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
cb.set_label("head-set Jaccard", fontsize=6)
cb.ax.tick_params(labelsize=5.2)
js = M[np.triu_indices(len(models), 1)]
ax.set_title("c  The model decides the head set", loc="left", fontsize=7.5, fontweight="bold")
ax.text(0.02, 0.02, f"median {np.median(js):.3f}", transform=ax.transAxes,
        ha="left", va="bottom", fontsize=5.8,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.4))

# ---------------------------------------------------------------- d: task decoupling
D = pd.read_csv(os.path.join(DATA, "DETECTION_POOL_1242.csv")).dropna(
    subset=["ipsae_min", "t2b_q25", "fnat_min"])
g = D.groupby("target")
D["r_ip"] = g.ipsae_min.transform(lambda s: s.rank(pct=True))
D["r_t2b"] = g.t2b_q25.transform(lambda s: s.rank(pct=True))
D["r_fn"] = D.groupby("target").fnat_min.transform(lambda s: s.rank(pct=True))
D["two"] = (D.r_t2b + D.r_fn) / 2


def ap(y, s):
    o = np.argsort(-np.asarray(s, float), kind="stable")
    yy = np.asarray(y, float)[o]
    tp = np.cumsum(yy)
    return float(((tp / np.arange(1, len(yy) + 1)) * yy).sum() / yy.sum())


def macro(frame, col):
    return float(np.mean([ap(f.binding.values, f[col].values) for _, f in frame.groupby("target")
                          if f.binding.sum() > 0]))


det_ipsae, det_two = macro(D, "r_ip"), macro(D, "two")
scr_ipsae = float(np.mean([ap(f.h.values, f.ipsae_mean.values) for _, f in C.groupby("target")
                           if f.h.sum() > 0]))
scr_comp = float(np.mean([ap(f.h.values, f.sc_ZFDRA.values) for _, f in C.groupby("target")
                          if f.h.sum() > 0]))

rng = np.random.default_rng(0)
nulls = []
for _ in range(300):
    d = D.copy()
    d["binding"] = d.groupby("target").binding.transform(lambda s: rng.permutation(s.values))
    nulls.append(np.mean([ap(f.binding.values, f["two"].values) for _, f in d.groupby("target")
                          if f.binding.sum() > 0]))
null95 = float(np.percentile(nulls, 95))

ax = axes[1, 1]
ys = [1.0, 0.0]
pairs = [(det_ipsae, det_two, "detection", "ipSAE", "two-axis"),
         (scr_ipsae, scr_comp, "screening", "mean ipSAE", "three-axis")]
for y, (base, chall, lab, nb, nc) in zip(ys, pairs):
    ax.plot([base, chall], [y, y], color="0.55", lw=1.2, zorder=1)
    ax.scatter([base], [y], s=26, color="#0072B2", zorder=2)
    ax.scatter([chall], [y], s=26, color="#D55E00", zorder=2)
    ax.text(base, y + 0.13, f"{nb} {base:.3f}", ha="center", fontsize=5.6, color="#0072B2")
    ax.text(chall, y - 0.20, f"{nc} {chall:.3f}", ha="center", fontsize=5.6, color="#D55E00")
ax.plot([null95, null95], [0.80, 1.20], color="0.4", ls=":", lw=0.9)
ax.text(null95 + 0.006, 0.70, f"null 95th {null95:.3f}", fontsize=5.2, color="0.35")
ax.set_yticks(ys)
ax.set_yticklabels(["detection\n(1,088 designs)", "screening\n(238 designs)"], fontsize=6)
ax.set_xlim(0.35, 0.63)
ax.set_ylim(-0.7, 1.5)
ax.set_xlabel("macro average precision", fontsize=6.5)
ax.tick_params(labelsize=5.8)
ax.spines[["top", "right"]].set_visible(False)
ax.set_title("d  Task ordering of constructions", loc="left", fontsize=7.5, fontweight="bold")

plt.tight_layout()
fig.savefig(os.path.join(HERE, "figure2.png"), dpi=600)
fig.savefig(os.path.join(HERE, "figure2.pdf"))
print("figure2.png written")
print("a: all-run zero rate", float(S3.loc[S3.architecture == "all", "zero_ipsae_pct"].iloc[0]),
      "range", float(z.zero_ipsae_pct.min()), float(z.zero_ipsae_pct.max()))
print("b: median", round(float(V.within_share.median()), 3),
      "range", round(float(V.within_share.min()), 3), round(float(V.within_share.max()), 3))
print("c: median Jaccard", round(float(np.median(js)), 3),
      "range", round(float(js.min()), 3), round(float(js.max()), 3))
print("d:", round(det_ipsae, 3), round(det_two, 3), "null95", round(null95, 3),
      "|", round(scr_ipsae, 3), round(scr_comp, 3))
