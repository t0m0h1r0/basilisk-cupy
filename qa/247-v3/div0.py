"""E: issue 247, R4 — h max|div u_f| / U_ref right after start() (t = 0), which design/168 includes and the per-step
monitor leaves out. Every run of the r0 record up to N = Nmax is set up again at the record's commit and stopped right
after start(). cwd = a checkout of the record's commit; usage: div0.py RECORD.json.gz NMAX"""
import gzip, json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.getcwd())
import numpy as np
REC, NMAX = sys.argv[1], int(sys.argv[2])
class Stop(BaseException): pass
def one(item):
    key, fn, kw, rec_div, rec_umax = item
    from cases import r0_eval as E
    from basilisk_cupy.time import basilisk_centered as bc
    from basilisk_cupy.backend import to_numpy
    seen, orig = [], bc.CenteredNS.start
    def start(self, *a, **k):
        r = orig(self, *a, **k)
        fx, fy = (to_numpy(c) for c in self.uf.components); nx, ny = self.grid.n
        d = float(np.abs((fx[1:nx + 1, :] - fx[:nx, :]) + (fy[:, 1:ny + 1] - fy[:, :ny])).max())
        um = float(np.sqrt(sum(to_numpy(c.interior) ** 2 for c in self.u.components)).max())
        seen.append((d, um)); raise Stop
    bc.CenteredNS.start = start
    try:
        E.run_one(E.config("r0"), fn, dict(kw))
    except Stop:
        pass
    except Exception as e:
        return key, None, repr(e)[:80], rec_div
    finally:
        bc.CenteredNS.start = orig
    if not seen: return key, None, "start() not reached", rec_div
    d, um = seen[0]
    return key, d / (um if um > 0 else 1.0), None, rec_div
if __name__ == "__main__":
    doc = json.load(gzip.open(REC, "rt"))
    items = []
    for k, r in doc["runs"].items():
        if not r.get("fn") or (r.get("args") is None) or r.get("seeded"): continue
        kw = dict(r["args"])
        n = kw.get("N") or (kw.get("n") if isinstance(kw.get("n"), int) else None) or (r.get("n") if isinstance(r.get("n"), int) else None)
        if n is None or n > NMAX: continue
        items.append((k, r["fn"], kw, (r.get("monitor") or {}).get("divergence_max"), None))
    print("runs set up again: %d of %d records (N <= %d, seeded runs left out)" % (len(items), len(doc["runs"]), NMAX))
    with Pool(8) as p: out = p.map(one, items, chunksize=1)
    fail = [(k, e) for k, v, e, _ in out if v is None]
    over = sorted([(v, k, rd) for k, v, e, rd in out if v is not None and v > 1e-8], reverse=True)
    from collections import Counter
    print("not reached / error: %d %s" % (len(fail), fail[:4]))
    print("t = 0 divergence > 1e-8: %d of %d" % (len(over), len(out) - len(fail)), dict(Counter(k.split('|')[0] for _, k, _ in over)))
    for v, k, rd in over[:10]: print("   %-48s t=0: %.3g | record's divergence_max (t > 0): %s" % (k, v, None if rd is None else "%.3g" % rd))
    ok = [(v, k) for k, v, e, _ in out if v is not None]
    print("largest t = 0 value overall:", "%.3g %s" % max(ok))
