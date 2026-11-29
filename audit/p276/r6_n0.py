"""design/264 2.2・design/168 R6 の n0（擾乱なしの本の、最初の 1/8 区間の max|u|）が、R6 の初期の過渡で上限 1e-8 を超えるか。
静止液滴（厳密な曲率、中心 (0.5, 0.5)、N = 32・64、t = 1）の 8 区間の max|u|。cases.r0_combined_tension.static_drop。
  PYTHONPATH=. python audit/p276/r6_n0.py"""
import multiprocessing as mp
import os


def job(a):
    os.environ["OMP_NUM_THREADS"] = "1"
    import numpy as np

    from basilisk_cupy.time.basilisk_centered import CenteredNS
    import cases.r0_combined_tension as r

    conf, n, off = a
    hist = []
    orig = CenteredNS.step

    def step(self, *x, **k):
        orig(self, *x, **k)
        u, v = np.asarray(self.u[0].interior), np.asarray(self.u[1].interior)
        hist.append((float(self.clock.t), float(np.hypot(u, v).max()),
                     float(np.hypot(u - u.mean(), v - v.mean()).max())))

    CenteredNS.step = step
    import importlib
    fr = importlib.import_module("basilisk_cupy.interface.fractions")
    h, of = 1.0 / n, fr.fraction
    fr.fraction = lambda g, f, **kw: of(g, lambda x, y: f(x - 0.3 * h * off, y - 0.2 * h * off), **kw)
    out = r.static_drop(conf, n=n, curvature="exact")
    m = [max([h[1] for h in hist if k / 8 < h[0] <= (k + 1) / 8 + 1e-9] or [0.0]) for k in range(8)]
    late = max(h[2] for h in hist if h[0] >= 0.5)
    return "%-16s N%-3d off %d failed %s | m_k(max|u|) %s | max|u-U| in t>=0.5: %.1e" % (
        conf, n, off, out["failed"], " ".join("%.1e" % x for x in m), late)


if __name__ == "__main__":
    import cases.r0_combined_tension as r

    with mp.get_context("spawn").Pool(4) as p:
        for line in p.map(job, [(c, n, off) for c in ("d1+d2lim",) for n in (32, 64) for off in (0, 1)]):
            print(line, flush=True)
