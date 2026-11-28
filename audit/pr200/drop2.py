"""監修：静止液滴（周期、R=0.2、密度比 1000、数値の曲率、σ=1、μ ×1 と ×1/100、N=32・64、2000 ステップ）を c-lib と c で。
max|u| の推移（200 ステップごとの区間の最大）と、f の [0,1] からのはみ出し。"""
import os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
sys.path.insert(0, ".")

def job(a):
    name, n, mus, steps = a
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.interface.fractions import fraction
    from basilisk_cupy.interface.two_phase import TwoPhase
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    g = CartesianGrid((n, n))
    ns = CenteredNS(g, periodic=(0, 1), tolerance=1e-10, mu=1e-2 * mus)
    kw = dict(conserving_consistent=True, conserving_slope_limit=3.0) if name != "c-lib" else {}
    if name == "noncons":
        kw = {}
    ns.project_start = name == "c"
    f0 = np.asarray(fraction(g, lambda x, y: 0.04 - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))
    tp = TwoPhase(ns, CellField.from_interior(g, f0, BoundaryConditions.periodic(2)), rho1=1.0, rho2=1e-3, mu1=1e-2 * mus,
                  mu2=1e-2 * mus / 55, conserving=name != "noncons", **kw)
    tp.add_surface_tension(1.0)
    ns.start()
    seg, m, over = [], 0.0, 0.0
    mean_seg, fl_seg, ms, fs = 0.0, 0.0, [], []
    for s in range(steps):
        ns.step()
        u = float(max(np.abs(c.interior).max() for c in ns.u.components))
        rho = np.clip(tp.f.interior, 0, 1) * (1 - 1e-3) + 1e-3
        U = [float((rho * c.interior).sum() / rho.sum()) for c in ns.u.components]
        fl = float(max(np.abs(c.interior - Ui).max() for c, Ui in zip(ns.u.components, U)))
        mean_seg = max(mean_seg, max(abs(x) for x in U)); fl_seg = max(fl_seg, fl)
        m = max(m, u)
        over = max(over, float(max(-tp.f.interior.min(), tp.f.interior.max() - 1)))
        if (s + 1) % (steps // 8) == 0:
            seg.append(m); m = 0.0
            ms.append(mean_seg); fs.append(fl_seg); mean_seg = fl_seg = 0.0
        if not np.isfinite(u) or u > 10:
            break
    extra = "\n      mean drift |U| per 1/8: %s\n      max|u - U|      per 1/8: %s" % (" ".join("%.1e" % v for v in ms), " ".join("%.1e" % v for v in fs))
    return "%-8s N=%-3d mu x%-5g steps %d t=%.2f: max|u| per 1/8: %s  f overshoot %.1e%s" % (
        name, n, mus, s + 1, ns.clock.t, " ".join("%.1e" % v for v in seg), over, extra)

if __name__ == "__main__":
    J = [("c", 32, 1.0, 4000), ("noncons", 32, 1.0, 4000), ("c", 32, 0.01, 2000), ("c", 64, 1.0, 4000)]
    with mp.get_context("spawn").Pool(8, maxtasksperchild=1) as pool:
        for line in pool.imap_unordered(job, J, chunksize=1):
            print(line, flush=True)
