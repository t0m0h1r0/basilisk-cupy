"""監修 #200：(a) design/168 の位置のうち A が測っていない (0.25, 0)、(0, 0.3) を c・d1 で。(b) T2 の静止液滴を、ライブラリの既定
（c-lib、修正なし）・c・d1 で。A の cases/r0_time179 の関数を使う。"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
sys.path.insert(0, ".")

def job(a):
    from cases import r0_time179 as t
    kind, kw = a
    if kind == "wave":
        r = t.capillary_wave(**kw)
        return "wave %-5s N=%-3d (dx, dy)=(%g, %g): damping %.5f period %.5f" % (kw["name"], kw["n"], kw["dx"], kw["dy"], r["damping"], r["period"])
    r = t.static_drop(**kw)
    return "drop %-6s mu x%-5g steps %d: first %.3e last %.3e growth %.2f  failed %s" % (kw["name"], kw.get("mu_scale", 0.01), kw.get("steps", 2000), r["umax_first"], r["umax_last"], r["growth"], r.get("failed"))

if __name__ == "__main__":
    J = [("drop", dict(name=s)) for s in ("c-lib", "c", "d1")]
    J += [("drop", dict(name="c-lib", mu_scale=1.0))]
    J += [("wave", dict(name=s, n=n, dx=dx, dy=dy)) for s in ("c", "d1") for n in (32, 64) for dx, dy in ((0.25, 0.0), (0.0, 0.3))]
    with mp.get_context("spawn").Pool(12, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(job, J, chunksize=1):
            print(line, flush=True)
