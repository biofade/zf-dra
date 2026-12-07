# -*- coding: utf-8 -*-
"""TOC graphic at 3.25 x 1.75 in with lettering that survives at final size."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

BASE = os.path.dirname(os.path.abspath(__file__))
GREY = "#4A4A4A"
BLUE, ORANGE, GREEN = "#0072B2", "#D55E00", "#009E73"

fig = plt.figure(figsize=(3.25, 1.75))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

boxes = [(1.5, 52, 27, "#EAF1F8", "confirmed bound\nminiproteins", "238 / 9 targets"),
         (37.0, 52, 26, "#E8F3EA", "interface scores", None),
         (72.5, 52, 26, "#FBEEE3", "affinity shortlist", "measure the top few")]
for x, y, w, fc, label, sub in boxes:
    ax.add_patch(FancyBboxPatch((x, y - 21), w, 42, boxstyle="round,pad=0.6,rounding_size=2",
                                fc=fc, ec=GREY, lw=0.6))
    ax.text(x + w / 2, (y + 17) if label == "interface scores" else y + 9, label, ha="center",
            va="center", fontsize=5.4, style="italic", color="#1A1A1A")
    if sub:
        ax.text(x + w / 2, y - 12, sub, ha="center", va="center", fontsize=5.0, color=GREY)

for label, colour, yy in [("ipSAE t2b q25", BLUE, 56), ("rim compactness", ORANGE, 47),
                          ("contact recovery", GREEN, 38)]:
    ax.add_patch(plt.Rectangle((38.6, yy - 2.4), 3.2, 4.8, color=colour, lw=0))
    ax.text(42.8, yy, label, ha="left", va="center", fontsize=5.2, color="#1A1A1A")

for x0, x1 in [(28.5, 36.8), (64.0, 72.2)]:
    ax.add_patch(FancyArrowPatch((x0, 52), (x1, 52), arrowstyle="-|>", mutation_scale=5, lw=0.7, color=GREY))

ax.text(50, 20, "Fixed-weight rank aggregation", ha="center", va="center", fontsize=5.8, color="#1A1A1A")
ax.plot([4, 96], [13.5, 13.5], color=GREY, lw=0.4)
ax.text(50, 7.5, "screening inside an already-bound pool; binder detection out of scope", ha="center", va="center",
        fontsize=5.0, style="italic", color="#1A1A1A")

fig.savefig(os.path.join(BASE, "TOC_graphic.png"), dpi=600)
fig.savefig(os.path.join(BASE, "TOC_graphic.svg"))
print("TOC graphic written at 3.25 x 1.75 in")
