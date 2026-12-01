"""E: what the 604be65 reading puts out as a ratio on small real runs (host busy: times not used)."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd())
from prototypes.mac_v2 import cost as C
for row, kind, n in (("W1", "shear", 32), ("W3", "poiseuille", 32)):
    p = C.prototype(row, kind, n, 6, 1)
    c = C.current(row, kind, n, 6, 1)
    pc = p["pressure_calls"]
    C.CASES = ((row, kind, n),)
    rows = [dict(r, load_high=False) for r in (p, c)]
    rd = C.read(rows)[0]
    print(row, kind, n, "| prototype outer/step %.1f, pressure calls used %d of %d" % (p["split"]["outer_iterations"]["mean"], pc["calls_used"], pc["calls"]),
          "| inner (diagonal-PCG) its/step %.1f, current viscous multigrid cycles/step %.1f" % (p["split"]["inner_iterations"]["mean"], c["split"]["viscous_cycles"]["mean"]))
    print("    reading ratios:", {k: (None if v["ratio"] is None else round(v["ratio"], 2)) for k, v in rd["ratios"].items()})
