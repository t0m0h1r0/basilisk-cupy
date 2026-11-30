"""E: PR 325 — v3's t = 0 divergence measured again, independently. Every run of a record (N <= NMAX) is set up at the
record's commit with the record's configuration and arguments and run for ONE step: t = 0 value from the face velocity
after start, and the first step's monitor entry compared with the record's (is it the same set-up?).
cwd = a checkout of the record's commit; usage: remeasure.py RECORD.json.gz THEIRS.json NMAX NP"""
import gzip, json, math, os, sys
from multiprocessing import get_context
sys.path.insert(0, os.getcwd())
class Stop(BaseException): pass
def one(a):
    key, conf, fn, args = a
    import numpy as np
    from cases import r0_eval as E
    from basilisk_cupy.backend import to_numpy
    got = {"n": 0}; orig = E._monitor_step
    def step(ns, mon):
        fresh = "P0" not in mon
        orig(ns, mon)
        if fresh:
            fx, fy = (to_numpy(c) for c in ns.uf.components); nx, ny = ns.grid.n
            got["div"] = float(np.abs((fx[1:nx + 1, :] - fx[:nx, :]) + (fy[:, 1:ny + 1] - fy[:, :ny])).max())
            got["uref"] = mon["uref"]
        else:
            got["first"] = mon["series"][0][:4]
            raise Stop
    E._monitor_step = step
    try:
        E.run_one(conf, fn, dict(args))
    except Stop:
        pass
    except Exception as e:
        got["error"] = repr(e)[:120]
    finally:
        E._monitor_step = orig
    return key, got
if __name__ == "__main__":
    rec, theirs, nmax, npr = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    d = json.load(gzip.open(rec, "rt")); T = json.load(open(theirs))["values"]; R = d["runs"]
    sys.path.insert(0, os.getcwd())
    from cases import r0_eval as E
    plan = {}                                     # the evaluation's own job list at this commit: key -> its configuration
    for row, mk in E.ROWS.items():
        if mk:
            for k, conf, fn, kw in mk(d["config"], False):
                plan[k] = (conf, fn, kw)
    jobs, unplanned = [], []
    for k, r in R.items():
        a = r.get("args") or {}
        n = a.get("N") or (a.get("n") if isinstance(a.get("n"), int) else None) or (r.get("n") if isinstance(r.get("n"), int) else None)
        if not r.get("fn") or (n is not None and n > nmax):
            continue
        if k in plan: jobs.append((k,) + plan[k])
        else: unplanned.append(k)
    print("jobs from the evaluation's own list %d | record runs not in it %d %s | with another configuration than the record's %d" % (len(jobs), len(unplanned), unplanned[:3], sum(j[1] != d["config"] for j in jobs)))
    with get_context("spawn").Pool(npr) as p: out = dict(p.map(one, jobs, chunksize=1))
    close = lambda x, y, rel=1e-6, ab=1e-12: abs(x - y) <= max(rel * max(abs(x), abs(y)), ab)
    err = {k: v["error"] for k, v in out.items() if "div" not in v}
    setup_diff, value_diff, flip, over, nofirst = [], [], [], [], 0
    for k, g in out.items():
        if "div" not in g: continue
        v = g["div"] / g["uref"]
        t = T[k]["div_t0"]
        if (v > 1e-8) != (t > 1e-8): flip.append((k, v, t))
        elif v > 1e-8 and not close(v, t, 1e-3, 0): value_diff.append((k, v, t))
        if v > 1e-8: over.append(k)
        s = (R[k].get("monitor") or {}).get("series")
        if "first" not in g or not s or not s[0]: nofirst += 1; continue
        rf = s[0][0][:4]
        if not (close(g["first"][0], rf[0]) and close(g["first"][1], rf[1], 1e-6, 1e-10)): setup_diff.append((k, g["first"][:2], rf[:2]))
    print("set up again %d of %d | no value %d %s" % (len(out), len(R), len(err), list(err.items())[:2]))
    print("over 1e-8: mine %d | theirs among these %d | verdict flips %d %s | over-values differing >0.1%% %d %s" % (len(over), sum(T[k]["div_t0"] > 1e-8 for k in out), len(flip), flip[:3], len(value_diff), value_diff[:2]))
    print("first step (t, max speed) differs from the record's: %d %s | no first step to compare %d" % (len(setup_diff), setup_diff[:3], nofirst))
    allv = [(k, g["div"] / g["uref"], T[k]["div_t0"]) for k, g in out.items() if "div" in g]
    bad = [(k, a, b) for k, a, b in allv if not close(a, b, 1e-6, 1e-15)]
    print("all values against theirs: compared %d, differing %d %s" % (len(allv), len(bad), bad[:3]))
    json.dump({"over": sorted(over)}, open(os.environ["OUT"], "w"))
