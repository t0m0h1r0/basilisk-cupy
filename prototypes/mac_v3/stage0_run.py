"""#319 V-3 stage 0 again on one version (C's important 1 on the stage-1 plan, F's assignment): Y0-1, Y0-2, Y0-3,
Y0-5, Y0-5b (17.9 (3)), Y0-6, Y0-7, Y0-8 (rows 1-32), Y0-9, Y0-10 (c; a, b, f in the design's placements on both
paths: y010f) and Y0-11 (a record row), all from the current code, one record
(docs/figures/mac_v3_stage0.json). Y0-4: not run (on hold; 17.6a (1)'s exception). Y0-7 compares with V-2's production
records (docs/figures/mac_v2_main.part1-4.json.gz, the runs of the four parts joined: docs/notes/151)."""

import gzip
import json
import subprocess
import sys
import time

from prototypes.mac_v3 import y0
from prototypes.mac_v3.y08 import y08


def v2_runs():
    runs = {}
    for k in range(1, 5):
        with gzip.open("docs/figures/mac_v2_main.part%d.json.gz" % k) as fh:
            runs.update(json.load(fh)["runs"])               # keyed by the run's key (docs/notes/151)
    return runs


def main(out):
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    res = {"commit": commit, "rows": {}}

    def put(name, fn):
        t0 = time.time()
        r = fn()
        r = r if isinstance(r, dict) else {"result": r}
        r["seconds"] = time.time() - t0
        res["rows"][name] = r
        print("row=%s pass=%s %.0fs" % (name, r.get("pass"), r["seconds"]), flush=True)
    put("Y0-1", y0.y01)
    put("Y0-2", y0.y02)
    put("Y0-3", y0.y03)
    put("Y0-5", y0.y05)
    from prototypes.mac_v3.y05b import y05b
    put("Y0-5b", y05b)                                     # 17.9 (3); F: a stage-0 gate row (PR #436)
    put("Y0-8", y08)
    put("Y0-9", y0.y09)
    put("Y0-10", y0.y010)                                  # c (Y5, ratio 1000 vs 1); its a / b are superseded below
    from prototypes.mac_v3.y010f import run_all
    put("Y0-10abf", run_all)                               # 17.2b (4) in the design's placements, both paths
    from prototypes.mac_v3.y012 import y012
    put("Y0-12", y012)                                     # #445 (A): the static balance and the force timing
    put("Y0-6", lambda: {"runs": [y0.y06(n, sh) for sh in ("drop", (1, 1), (1, 2)) for n in (32, 64)]})
    res["rows"]["Y0-6"]["pass"] = all(r["pass"] for r in res["rows"]["Y0-6"]["runs"])
    recs = v2_runs()
    put("Y0-7", lambda: {"runs": [{k: v for k, v in y0.y07_compare(recs, n).items() if k not in ("v3_errors", "v2_errors")}
                                  for n in (32, 64)]})
    res["rows"]["Y0-7"]["pass"] = all(r["pass"] for r in res["rows"]["Y0-7"]["runs"])
    res["gate_rows"] = ["Y0-1", "Y0-2", "Y0-3", "Y0-5", "Y0-5b", "Y0-6", "Y0-7", "Y0-8", "Y0-12"]
    res["gate_pass"] = all(res["rows"][k].get("pass") for k in res["gate_rows"])
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1, default=float)
    print("stage=done gate_pass=%s" % res["gate_pass"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
