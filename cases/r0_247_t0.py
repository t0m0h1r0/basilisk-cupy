"""#247 E's Major 1 / #168: the t = 0 (after start) divergence of every run of a recorded evaluation, measured by
building each run again with the code of the record's own commit and stopping right after ``start`` (no step). The
records written before judge version 2026-11-30i have no t = 0 value; this gives it without running them again.

    # in a detached copy at the record's implementation commit (meta.implementation.commit):
    PYTHONPATH=<copy> python <this file> <record .json[.gz]> <out .json> [--np 8]

Per run key: h max|div u_f| / U_ref at t = 0 (U_ref as the record's monitor made it at that commit), and whether it
exceeds 1e-8 (design/168 R4's level). A compound record runs only until its first ``start`` (its first run).

The runs, each with ITS OWN configuration (a record holds the runs of the compared configurations too), come from the
entry's job lists (``ROWS``) of that commit, not from the record's main configuration (PR #325 E's Major 2). Each run
takes one step, and that step (time, largest speed) is compared with the record's first monitored step: a run whose
first step differs from the record is reported (``first_step_match`` false).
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
        elif mon.get("series"):                            # the first step: compared with the record
            got[0]["step1"] = list(mon["series"][0][:2])
            raise _Stop()

    E._monitor_step = first
    try:
        kw = args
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
    return {"div_t0": v, "div_abs": g["div"], "uref": g["uref"], "over": v > LEVEL, "step1": g.get("step1")}


def _job(a):
    key, conf, fn, args, rec_step1 = a
    r = t0_of(conf, fn, args)
    s1 = r.get("step1")
    if rec_step1 is None or s1 is None:
        r["first_step_match"] = None
    else:
        r["first_step_match"] = all(abs(x - y) <= 1e-9 * max(abs(x), abs(y), 1e-300) for x, y in zip(s1, rec_step1))
    r["record_step1"] = rec_step1
    return key, r


def jobs_of(doc):
    """(key, the run's own configuration, fn, kwargs, the record's first step) from the entry's ROWS (this commit)."""
    from cases import r0_eval as E

    conf = E.config(doc["config"]["name"]) if hasattr(E, "config") else doc["config"]
    J = {}
    for r in doc["rows"]:
        if E.ROWS.get(r):
            for key, c, fn, kw in E.ROWS[r](conf, bool(doc.get("quick"))):
                J.setdefault(key, (c, fn, kw))
    out = []
    for key, rec in doc["runs"].items():
        if key not in J:
            continue
        c, fn, kw = J[key]
        ser = ((rec.get("monitor") or {}).get("series") or [[]])[0] if isinstance(rec, dict) else []
        out.append((key, c, fn, kw, list(ser[0][:2]) if ser else None))
    return out


def main():
    src, out = sys.argv[1], sys.argv[2]
    npr = int(sys.argv[sys.argv.index("--np") + 1]) if "--np" in sys.argv else 8
    doc = _load(src)
    jobs = jobs_of(doc)
    missing = sorted(set(doc["runs"]) - {j[0] for j in jobs})
    res = {}
    with mp.get_context("spawn").Pool(npr) as pool:
        for k, r in pool.imap_unordered(_job, jobs):
            res[k] = r
            print("done %s %s" % (k, "%.3e" % r["div_t0"] if "div_t0" in r else r.get("error")), flush=True)
    over = sorted(k for k, r in res.items() if r.get("over"))
    errs = sorted(k for k, r in res.items() if "error" in r)
    mism = sorted(k for k, r in res.items() if r.get("first_step_match") is False)
    unk = sorted(k for k, r in res.items() if r.get("first_step_match") is None)
    with open(out, "w") as fh:
        json.dump({"source": os.path.basename(src), "commit": (doc.get("meta") or {}).get("implementation"),
                   "runs": len(res), "over": over, "errors": errs, "first_step_mismatch": mism,
                   "first_step_not_compared": unk, "not_in_job_lists": missing, "values": res}, fh, indent=1,
                  default=float)
    print("runs %d, over 1e-8: %d, errors %d, first step mismatch %d, not compared %d, not in the job lists %d"
          % (len(res), len(over), len(errs), len(mism), len(unk), len(missing)))


if __name__ == "__main__":
    main()
