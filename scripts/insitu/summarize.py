"""Key contrasts of every analysis variant (results/insitu/<tag>/) -> results/insitu/summary_variants.json.

Usage: uv run python scripts/insitu/summarize.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT as D  # noqa: E402
KEYS = ["K1_logfO_peak", "K1_logfO_late", "K1_logfO_pre", "K3_dElate_ion", "K3_dElate_O", "K3_dElate_H", "K4_Epre_ion",
        "K4_Epre_O", "K4_Epre_H", "K5match_dElate_ion", "IDX_late_SMR"]


def fmt(x):
    if not x or x.get("est") is None:
        return None
    if "ratio" in x:
        return {"ratio": round(x["ratio"], 2), "ci": [round(v, 2) for v in x["ratio_ci95"]], "p": x["p"]}
    return {"est": round(x["est"], 2), "ci": [round(v, 2) for v in x["ci95"]], "p": x["p"]}


out = {}
for d in sorted(p for p in D.iterdir() if p.is_dir() and (p / "verdict.json").exists()):
    c = json.loads((d / "contrasts.json").read_text())["contrasts"]
    v = json.loads((d / "verdict.json").read_text())
    o = {"combined": {k: fmt(c["combined"].get(k)) for k in KEYS},
         "RBSP": {k: fmt(c["per_mission"].get(k, {}).get("RBSP")) for k in KEYS},
         "Arase": {k: fmt(c["per_mission"].get(k, {}).get("Arase")) for k in KEYS},
         "O_share_K3": c.get("O_share_K3"), "closure_SMR": c.get("closure_SMR"), "verdict": v}
    if "K2" in c:
        o["K2"] = {s: {"comb": fmt(c["K2"][s]["combined"]),
                       **{m: {"tauF1": round(x["tau_F1_h"], 1), "tauF3": round(x["tau_F3_h"], 1), **(fmt(x) or {})}
                          for m, x in c["K2"][s]["per_mission"].items()}} for s in c["K2"]}
    out[d.name] = o
(D / "summary_variants.json").write_text(json.dumps(out, indent=1, default=str))
for k, o in out.items():
    vv = o["verdict"]
    print(k, "| A'", vv["A_prime_supported"], "P", vv["P_supported"], "both", vv["both_partition"], "none", vv["none_outside_L3_6"], "inc", vv["inconclusive"])
    for kk in KEYS:
        print("   ", kk, o["combined"][kk], "R", o["RBSP"][kk], "A", o["Arase"][kk])
    if "K2" in o:
        for s, x in o["K2"].items():
            print("    K2", s, x)
