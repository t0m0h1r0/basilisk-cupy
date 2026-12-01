"""Y0-10e (PR #417): with the predictor's A_T, Y0-6 (six runs), Y0-7 (N = 32, 64 against V-2's records) and Y0-9
again; the record docs/figures/mac_v3_y010e.json."""
import json
import subprocess
import sys

from prototypes.mac_v3.y0 import y06, y07_compare, y09

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "docs/figures/mac_v3_y010e.json"
    recs = json.load(open(sys.argv[2]))["runs"] if len(sys.argv) > 2 else None
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = {"commit": commit, "y06": [y06(n, sh) for sh in ("drop", (1, 1), (1, 2)) for n in (32, 64)]}
    for r in res["y06"]:
        print("done y06", r["shape"], r["n"], r["pass"], flush=True)
    if recs is not None:
        res["y07"] = [{k: v for k, v in y07_compare(recs, n).items() if k not in ("v3_errors", "v2_errors")}
                      for n in (32, 64)]
        for r in res["y07"]:
            print("done y07", r["n"], r["max_relative_difference"], r["pass"], flush=True)
    res["y09"] = y09()
    print("done y09", res["y09"]["pass"], flush=True)
    res["pass"] = all(r["pass"] for r in res["y06"]) and all(r["pass"] for r in res.get("y07", [])) and \
        res["y09"]["pass"]
    json.dump(res, open(out, "w"), indent=1, default=float)
