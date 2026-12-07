# -*- coding: utf-8 -*-
import os
import docx

base = r"F:\DSH_Galatea\Affinity_Intelligence\LIFT99_PAPER"
for f in ["ZF-DRA_Paper_manuscript.docx", "ZF-DRA_Paper_eq.docx", "ZF-DRA_Manuscript_COLOR_final.docx"]:
    p = os.path.join(base, f)
    d = docx.Document(p)
    s = " ".join(x.text for x in d.paragraphs)
    print(f, "| FIG:", s.count("[[FIG"), "| EQ:", s.count("[[EQ"), "| shapes:", len(d.inline_shapes))
