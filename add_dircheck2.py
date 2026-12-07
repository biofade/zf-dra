# -*- coding: utf-8 -*-
"""Insert the direction-check paragraph into build_paper_v1.py's METHODS list."""
import io

p = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER\scripts\build_paper_v1.py"
s = io.open(p, encoding="utf-8").read()

anchor = ' ("b", "Metrics and inference."),'
if anchor not in s:
    # the file uses a different quoting/indent; locate the marker line
    import re
    m = re.search(r'\(\s*"b",\s*"Metrics and inference\."\s*\),', s)
    if not m:
        raise SystemExit("marker not found")
    anchor = m.group(0)

new = ''' ("b", "Direction check for the compactness term."),
 ("p", "Two public structural resources were used, and used only, to check the sign of the "
       "compactness term: a curated set of antibody-antigen complexes [14] and a unified antibody and "
       "nanobody design dataset [15]. Neither resource is part of, derived from, or affiliated with the "
       "design release analysed here, and neither contributes designs, labels or predictions to any "
       "benchmark reported above. The check concerns the direction of a single term and is not an "
       "external validation of the score."),
''' + anchor

s = s.replace(anchor, new, 1)
io.open(p, "w", encoding="utf-8").write(s)
print("patched build_paper_v1.py METHODS")
