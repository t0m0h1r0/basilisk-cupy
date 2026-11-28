"""監修 #201：「現行の毛管波の減衰の超過は時間 1 次（近似射影）」なら、格子を固定して Δt を 1/2、1/4 にすると超過はほぼ比例して減る。
A の capillary_wave を、時間刻みの上限 DT を与えて走らせる。"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
sys.path.insert(0, ".")

def job(a):
    name, n, frac = a
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_time179 as t
    base = {32: 1.96e-3, 64: 6.64e-4, 16: 5.5e-3}[n]
    orig = CenteredNS.start
    if frac is not None:
        def start(self, *args, **kw):
            self.DT = base * frac
            orig(self, *args, **kw)
        CenteredNS.start = start
    r = t.capillary_wave(name, n=n)
    CenteredNS.start = orig
    return "%-3s N=%-3d dt x%-4s steps %5d: damping(column) %.5f  excess %+.5f | fourier %.5f  excess %+.5f  period %.5f" % (
        name, n, frac or 1, r["steps"], r["damping_column"], r["damping_column"] - 0.7146626, r["damping"], r["damping"] - 0.7146626, r["period_column"])

if __name__ == "__main__":
    J = [(s, n, f) for s in ("c", "d1") for n in (16, 32) for f in (None, 0.5, 0.25, 0.125)] + [("c", 64, None), ("c", 64, 0.5)]
    with mp.get_context("spawn").Pool(10, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(job, J, chunksize=1):
            print(line, flush=True)
