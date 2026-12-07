# -*- coding: utf-8 -*-
"""Add the direction-check paragraph that cites refs 14 and 15, then rebuild."""
import io

p = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\scripts\build_final.py"
s = io.open(p, encoding="utf-8").read()

anchor = ' ("b", "Metrics and inference."),'
new = ''' ("b", "Direction check for the compactness term."),
 ("p", "Two public structural resources were used, and used only, to check the sign of the "
       "compactness term: a curated set of antibody-antigen complexes [14] and a unified antibody and "
       "nanobody design dataset [15]. Neither resource is part of, derived from, or affiliated with the "
       "design release analysed here, and neither contributes designs, labels or predictions to any "
       "benchmark reported above. The check concerns the direction of a single term and is not an "
       "external validation of the score."),
''' + anchor

assert anchor in s
s = s.replace(anchor, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("inserted direction-check paragraph")
