"""#247 E's Major 1 / #168: the t = 0 (after start) divergence of every run of a recorded evaluation, measured by
building each run again with the code of the record's own commit and stopping right after ``start`` (no step). The
records written before judge version 2026-11-30i have no t = 0 value; this gives it without running them again.

    # in a detached copy at the record's implementation commit (meta.implementation.commit):
    PYTHONPATH=<copy> python <this file> <record .json[.gz]> <out .json> [--np 8]

Per run key: h max|div u_f| / U_ref at t = 0 (U_ref as the record's monitor made it at that commit), and whether it
exceeds 1e-8 (design/168 R4's level). A compound record runs only until its first ``start`` (its first run).
"""

from __future__ import annotations

import gzip
import json
import math
import multiprocessing as mp
import os
import sys

LEVEL = 1e-8


class _Stop(BaseException):                               # not an Exception: no case catches it as "failed"
    pass


def _load(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rt") as fh:
            return json.load(fh)
    with open(path) as fh:
        return json.load(fh)


def t0_of(conf, fn, args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    import numpy as np

    from basilisk_cupy.backend import to_numpy
    from cases import r0_eval as E

    got = []
    orig = E._monitor_step

    def first(ns, mon):
        fresh = "P0" not in mon
        orig(ns, mon)
        if fresh:
            fx, fy = (to_numpy(c) for c in ns.uf.components)
            nx, ny = ns.grid.n
            div = float(np.abs((fx[1:nx + 1, :] - fx[:nx, :]) + (fy[:, 1:ny + 1] - fy[:, :ny])).max())
            got.append({"div": div, "uref": mon.get("uref"), "n": [int(nx), int(ny)]})
            raise _Stop()

    E._monitor_step = first
    try:
        kw = {k: (tuple(v) if isinstance(v, list) and k in ("U", "offset", "boost") else v) for k, v in args.items()}
        try:
            E.run_one(conf, fn, kw)
        except _Stop:
            pass
        except Exception as exc:  # noqa: BLE001
            return {"error": repr(exc)[:200]}
    finally:
        E._monitor_step = orig
    if not got:
        return {"error": "no start reached"}
    g = got[0]
    v = g["div"] / g["uref"] if g["uref"] else math.inf
    return {"div_t0": v, "div_abs": g["div"], "uref": g["uref"], "over": v > LEVEL}


def _job(a):
    key, conf, fn, args = a
    return key, t0_of(conf, fn, args)


def main():
    src, out = sys.argv[1], sys.argv[2]
    npr = int(sys.argv[sys.argv.index("--np") + 1]) if "--np" in sys.argv else 8
    doc = _load(src)
    conf = doc["config"]
    jobs = [(k, conf, r.get("fn"), r.get("args") or {}) for k, r in doc["runs"].items()
            if isinstance(r, dict) and r.get("fn")]
    res = {}
    with mp.get_context("spawn").Pool(npr) as pool:
        for k, r in pool.imap_unordered(_job, jobs):
            res[k] = r
            print("done %s %s" % (k, "%.3e" % r["div_t0"] if "div_t0" in r else r.get("error")), flush=True)
    over = sorted(k for k, r in res.items() if r.get("over"))
    errs = sorted(k for k, r in res.items() if "error" in r)
    with open(out, "w") as fh:
        json.dump({"source": os.path.basename(src), "commit": (doc.get("meta") or {}).get("implementation"),
                   "runs": len(res), "over": over, "errors": errs, "values": res}, fh, indent=1, default=float)
    print("runs %d, over 1e-8: %d, errors %d" % (len(res), len(over), len(errs)))


if __name__ == "__main__":
    main()
