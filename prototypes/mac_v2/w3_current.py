"""#319 B's audit 2 (F's item 3): V-2's W3 miss (viscosity ratio 55, the interface inside a cell) beside the current
method's existing R10 records (design/168; ``docs/figures/v3_r0.json.gz``, configuration r0, the library's viscosity
means "harmonic" and "arithmetic"). No new runs. Per group: the grid slope N = 64 -> 128 (max / L2, the three times),
and the N = 128 errors at t = tau.

Not the same comparison as design/319 12.7: the current runs took the library's adaptive dt (DT = h / 2 and the CFL
bound), not the prototype's fixed dt N = 0.069 (their step counts are recorded); the norms are each method's own
(the prototype: face values against the exact face averages; the current: cell values against the exact cell
averages, ``all``). The prototype's main form (harmonic + line fraction) is put beside the current's "harmonic", the
record variant (arithmetic + cell fraction) beside "arithmetic".

    python -m prototypes.mac_v2.w3_current <V-2 records (one JSON)> [--out docs/figures/mac_v2_w3_current.json]
"""

from __future__ import annotations

import argparse
import gzip
import json
import math

CUR = "docs/figures/v3_r0.json.gz"


def _slope(a, b):
    return math.log2(a / b) if a > 0 and b > 0 else None


def table(P, C):
    rows = []
    for kind in ("couette", "poiseuille"):
        for ratio in ((1.0, 55.0), (1000.0, 55.0)):
            for pos in ("centre", "0.3h"):
                out = {"kind": kind, "ratio": list(ratio), "position": pos}
                for shear in ("harmonic_line", "arithmetic_cell"):
                    e = {n: P["W3|%s|%s|%s|%d|%s" % (kind, ratio, pos, n, shear)] for n in (64, 128)}
                    s = [_slope(a[q], b[q]) for a, b in zip(e[64]["errors"], e[128]["errors"]) for q in ("max", "L2")]
                    out["prototype_" + shear] = {"slope_min": min(s), "slope_max": max(s),
                                                 "N128_tau_max": e[128]["errors"][-1]["max"],
                                                 "N128_tau_L2": e[128]["errors"][-1]["L2"], "N128_steps": e[128]["steps"]}
                drive = "couette/accel" if kind == "couette" else "poiseuille/force"
                for mean in ("harmonic", "arithmetic"):
                    key = {n: "R10|%s|%s|%s|%s|%d" % (mean, drive, ratio, pos, n) for n in (64, 128)}
                    a, b = C.get(key[64]), C.get(key[128])
                    if a is None or b is None:
                        out["current_" + mean] = {"status": "no record"}
                        continue
                    if a.get("failed") or b.get("failed") or not a.get("rows") or not b.get("rows"):
                        out["current_" + mean] = {"status": "failed", "N64": a.get("failed"), "N128": b.get("failed")}
                        continue
                    s = [_slope(x["error"]["all"][q], y["error"]["all"][q])
                         for x, y in zip(a["rows"], b["rows"]) for q in ("Linf", "L2")]
                    out["current_" + mean] = {"status": "ok", "slope_min": min(s), "slope_max": max(s),
                                              "N128_tau_max": b["rows"][-1]["error"]["all"]["Linf"],
                                              "N128_tau_L2": b["rows"][-1]["error"]["all"]["L2"], "N128_steps": b["steps"]}
                rows.append(out)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("--out", default="docs/figures/mac_v2_w3_current.json")
    a = ap.parse_args(argv)
    P = json.load(open(a.records))["runs"]
    C = json.load(gzip.open(CUR))["runs"]
    with open(a.out, "w") as fh:
        json.dump({"current_source": CUR, "rows": table(P, C)}, fh, indent=1)


if __name__ == "__main__":
    main()
