"""Format and (vii) check against the published control records (E judged them with A's tool and by re-run before)."""
import sys, os, gzip, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge as J
runs = J.load(sys.argv[1])["runs"]
for k, r in sorted(runs.items()):
    if k.split("|")[0] in ("Q2a", "Q2b", "Q3a", "Q3b"):
        c = r["kw"]["cfg"]
        word, info = J.vii(r, c["dtn"], c["n"], r["kw"]["t_end"])
        print("%-12s mine %-24s | record %s" % (k, word, r["reading"]))
