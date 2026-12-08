# -*- coding: utf-8 -*-
"""selftest.py - run audit_report.py on three published tables and check that it
reproduces the manuscript numbers.

    python selftest.py

Exit code 0 if every check passes.
"""
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
PY = sys.executable


def run(args):
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
        out = fh.name
    cmd = [PY, os.path.join(HERE, "audit_report.py")] + args + ["--json", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], r.stderr[-1500:])
        raise SystemExit("audit_report.py failed")
    data = json.load(open(out))
    os.unlink(out)
    return data


def close(a, b, tol=0.002):
    return a is not None and b is not None and abs(a - b) <= tol


fails = []


def check(name, ok, detail=""):
    print(("PASS  " if ok else "FAIL  ") + name + (f"  {detail}" if detail else ""))
    if not ok:
        fails.append(name)


# 1. main cohort
d = run(["--input", os.path.join(DATA, "COHORT_238.csv"), "--id", "full_name",
         "--target", "target", "--head", "h", "--score", "sc_ZFDRA",
         "--baseline", "ipsae_mean,sc_s_q25"])
check("238 macro AP 0.586", close(d["check1"]["macro_ap"], 0.586),
      f"{d['check1']['macro_ap']:.3f}")
rows = {r["budget"]: r for r in d["check3"]["rows"]}
check("budget 9 assays / 7 hits", rows["1 per target"]["assays"] == 9 and rows["1 per target"]["hits"] == 7)
check("budget 10% / 24 assays / 10 hits",
      rows["10% per target"]["assays"] == 24 and rows["10% per target"]["hits"] == 10)
check("budget 20% / 48 assays / 16 hits",
      rows["20% per target"]["assays"] == 48 and rows["20% per target"]["hits"] == 16)
check("EF 6.51 / 3.95 / 2.86",
      close(rows["1 per target"]["ef"], 6.51, 0.02) and close(rows["10% per target"]["ef"], 3.95, 0.02)
      and close(rows["20% per target"]["ef"], 2.86, 0.02))
base = {b["baseline"]: b for b in d["check4"]}
check("paired vs mean ipSAE +0.141", close(base["ipsae_mean"]["mean_delta"], 0.141),
      f"{base['ipsae_mean']['mean_delta']:+.3f}")
check("exact sign-flip p 0.1797 for mean ipSAE", close(base["ipsae_mean"]["exact_sign_flip_p"], 0.1797, 1e-4))
check("paired vs q25 +0.164", close(base["sc_s_q25"]["mean_delta"], 0.164),
      f"{base['sc_s_q25']['mean_delta']:+.3f}")
check("exact sign-flip p 0.0312 for q25", close(base["sc_s_q25"]["exact_sign_flip_p"], 0.0312, 1e-4))

# 2. TREM2 single campaign
d = run(["--input", os.path.join(DATA, "EXTERNAL_CHECK_TREM2_ORGANISER_RANKING.csv"),
         "--id", "design_id", "--target", "target", "--head", "head", "--score", "score"])
check("TREM2 macro AP 0.430", close(d["check1"]["macro_ap"], 0.430))
check("TREM2 exact permutation p 0.0416",
      close(d.get("single_target_exact", {}).get("p"), 0.0416, 1e-3),
      f"{d.get('single_target_exact', {}).get('p')}")

# 3. SAbDab external table
d = run(["--input", os.path.join(DATA, "TABLE_S16_external_sabdab.csv"), "--id", "pdb_id",
         "--target", "antigen", "--score", "n_contacts", "--label", "pKd",
         "--min-per-target", "10", "--score-sign", "-1", "--head-ties"])
check("SAbDab macro AP 0.224", close(d["check1"]["macro_ap"], 0.224),
      f"{d['check1']['macro_ap']:.3f}")
check("SAbDab 902 complexes / 25 antigens / 101 heads",
      d["check1"]["designs"] == 902 and d["check1"]["targets"] == 25 and d["check1"]["heads"] == 101)

# 4. composite reconstruction, perturbation and LOTO
d = run(["--input", os.path.join(DATA, "COHORT_238.csv"), "--id", "full_name",
         "--target", "target", "--head", "h", "--score", "sc_ZFDRA",
         "--components", "t2b_q25,support_contacts,fnat_min", "--weights", "2,1,1",
         "--signs", "1,-1,1", "--loto"])
check("composite rebuilt from components 0.586", close(d["check1"]["macro_ap"], 0.586),
      f"{d['check1']['macro_ap']:.3f}")
check("weight perturbation 0.517-0.586",
      close(d["check7"]["min"], 0.517) and close(d["check7"]["max"], 0.586),
      f"{d['check7']['min']:.3f}-{d['check7']['max']:.3f}")
check("expected random AP 0.2309",
      close(d.get("random_ap_macro"), 0.2309, 1e-3), f"{d.get('random_ap_macro')}")
check("paired interval -0.021 to +0.338",
      close(base["ipsae_mean"]["ci_low"], -0.021, 1e-3)
      and close(base["ipsae_mean"]["ci_high"], 0.338, 1e-3))
check("LOTO 0.539 / 6 firsts",
      close(d["check8"]["mean"], 0.539) and d["check8"]["firsts"] == 6,
      f"{d['check8']['mean']:.3f}, {d['check8']['firsts']}/9")

# 6. unit checks: independent implementations of the two core primitives
print("\nunit checks (independent implementations)")
import itertools
import shutil
import tempfile

import numpy as np
import pandas as pd

C = pd.read_csv(os.path.join(DATA, "COHORT_238.csv"))


def ap_bruteforce(y, s):
    """AP from its definition, position by position."""
    order = sorted(range(len(y)), key=lambda i: -s[i])
    hits = 0
    total = 0.0
    for rank, idx in enumerate(order, start=1):
        if y[idx] == 1:
            hits += 1
            total += hits / rank
    return total / sum(y)


f = C[C.target == "BHRF1"]
ap_audit = None
for line in subprocess.run([PY, os.path.join(HERE, "audit_report.py"),
                            "--input", os.path.join(DATA, "COHORT_238.csv"),
                            "--id", "full_name", "--target", "target", "--head", "h",
                            "--score", "sc_ZFDRA", "--json", os.path.join(tempfile.gettempdir(), "u.json")],
                           capture_output=True, text=True).stdout.splitlines():
    pass
import json as _json
ap_audit = _json.load(open(os.path.join(tempfile.gettempdir(), "u.json")))["check1"]["per_target"]
ap_audit = next(r["ap"] for r in ap_audit if r["target"] == "BHRF1")
check("AP definition equals the tool's value (BHRF1)", abs(ap_audit - ap_bruteforce(list(f.h), list(f.sc_ZFDRA))) < 1e-12,
      f"{ap_audit:.6f}")

# exact permutation on a small synthetic table vs enumeration
rng = np.random.default_rng(0)
mini = pd.DataFrame({"design_id": [f"d{i}" for i in range(10)],
                     "target": "T", "score": rng.normal(size=10).round(2),
                     "is_head": [0, 1, 0, 0, 0, 0, 1, 0, 0, 0]})
mp = os.path.join(tempfile.gettempdir(), "mini.csv")
mini.rename(columns={"is_head": "h"}).to_csv(mp, index=False)
mini_json = os.path.join(tempfile.gettempdir(), "mini.json")
subprocess.run([PY, os.path.join(HERE, "audit_report.py"), "--input", mp, "--id", "design_id",
                "--target", "target", "--head", "h", "--score", "score", "--json", mini_json],
               check=True, capture_output=True, text=True)
mj = _json.load(open(mini_json))
obs = mj["single_target_exact"]["ap"]
p_tool = mj["single_target_exact"]["p"]
cnt = tot = 0
for pos in itertools.combinations(range(10), 2):
    y = np.zeros(10)
    y[list(pos)] = 1
    ap = sum((j + 1) / (p + 1) for j, p in enumerate(pos)) / 2
    tot += 1
    if ap >= obs - 1e-12:
        cnt += 1
check("exact permutation equals enumeration", abs(cnt / tot - p_tool) < 1e-12,
      f"{p_tool:.4f}")

# control-table branch runs and reports
ctrl = os.path.join(tempfile.gettempdir(), "control.csv")
shuffled = C[["full_name", "target", "h", "sc_ZFDRA"]].copy()
shuffled["h"] = shuffled.groupby("target")["h"].transform(lambda x: x.sample(frac=1, random_state=1).values)
shuffled.to_csv(ctrl, index=False)
ctrl_json = os.path.join(tempfile.gettempdir(), "ctrl.json")
subprocess.run([PY, os.path.join(HERE, "audit_report.py"), "--input", os.path.join(DATA, "COHORT_238.csv"),
                "--id", "full_name", "--target", "target", "--head", "h", "--score", "sc_ZFDRA",
                "--control", ctrl, "--json", ctrl_json], check=True, capture_output=True, text=True)
cj = _json.load(open(ctrl_json))
check("control table check runs", cj.get("check6") is not None, str(cj.get("check6"))[:60])

print()
if fails:
    print(f"{len(fails)} check(s) failed: {fails}")
    sys.exit(1)
print("all checks passed")
