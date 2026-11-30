"""E: the published F rows: prototype errors vs the re-run's absolute errors; the ratio arithmetic."""
import json, sys
S = sys.argv[1]
pub = json.load(open("docs/figures/mac_v1_main_read.json")); mine = json.load(open(S + "/main_read.json"))
worst = rat = 0.0
for k, v in pub["F"].items():
    flow, nu, n, dt, t = k.split("|")
    a = mine["absolute_errors"]["V1|%s|%s|%s|%s|%s" % ("C" if flow == "mix" else "D", nu, n, dt, t)]["all" if flow == "mix" else "interior"]
    q = "L2" if flow == "mix" else "max"
    worst = max(worst, max(abs(a[x] - v["prototype"][x]) / a[x] for x in ("max", "L2")))
    rat = max(rat, abs(a[q] / v["current"][q] - v["ratio"]))
print("F pairs", len(pub["F"]), "prototype errors vs the re-run: worst relative", worst, "| ratio arithmetic worst", rat)
