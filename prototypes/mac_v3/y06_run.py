"""Y0-6 (design/319 17.3): all six runs (drop, bands (1, 1), (1, 2) x N = 32, 64), to t = 1."""
import json
import subprocess
import sys

from prototypes.mac_v3.y0 import y06

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "docs/figures/mac_v3_y06.json"
    rows = [y06(n, sh) for sh in ("drop", (1, 1), (1, 2)) for n in (32, 64)]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump({"commit": commit, "rows": rows, "pass": all(r["pass"] for r in rows)}, open(out, "w"), indent=1)
    for r in rows:
        print("done", r["shape"], r["n"], r["pass"], "%.1e %.1e %.1e" % (r["dev_max"], r["mass_max"], r["momentum_max"]),
              flush=True)
