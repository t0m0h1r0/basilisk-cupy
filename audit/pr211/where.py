"""監修 PR #211/#212：T5 の誤差の最大はどこにあるか。界面のセルからの距離 k（_band_cells の段数）ごとの最大誤差。
変種：c、d1（帯で切る）、d1 nocut（切らない）、d1 cut6（切る幅を 6 に広げる：誤差の山が切り口と一緒に動くか）。
usage: PYTHONPATH=. python audit/pr211/where.py"""
import os, sys, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")


def job(a):
    var, n = a
    warnings.filterwarnings("ignore")
    import cases.r0_time179 as T
    from basilisk_cupy.backend import to_numpy
    from basilisk_cupy.interface.fractions import fraction
    from cases.r0_combined import _band_cells
    from cases.r0p1_unsteady_viscous import BOOST, exact_cells, run

    width = T.BAND
    if var == "d1 nocut":
        T._band_mask = lambda tp: 1.0 + 0.0 * tp.f.interior
    if var == "d1 cut6":
        T.BAND = width = 6
    name = "c" if var == "c" else "d1"
    rec = {}
    circle = lambda grid: to_numpy(fraction(grid, lambda x, y: 0.04 - (x - 0.5) ** 2 - (y - 0.5) ** 2, refine=8))  # noqa: E731
    path = "/tmp/audit_t5_%s_%d.npy" % (var.replace(" ", "_"), n)
    with T.scheme(name, rec, f_init=circle):
        run(n, 0.5, flow="tg", nu=0.0, boost=True, variant="conserving", level="n", source="none", visc="be",
            ghost_fix=False, save=path, t_ends=(0.5,))
    tp = rec.pop("_tp")
    u = np.load(path)
    os.remove(path)
    ue, ve = exact_cells("tg", n, 0.5, 0.0, BOOST)
    e = np.hypot(u[0] - ue, u[1] - ve)
    prev = np.zeros(e.shape, bool)
    prof = []
    for k in range(0, 13):
        sel = np.asarray(to_numpy(_band_cells(tp.f.interior, tp, k))) > 0
        shell = sel & ~prev
        prof.append((float(e[shell].max()) if shell.any() else 0.0, float(e[shell].mean()) if shell.any() else 0.0))
        prev = sel
    far = float(e[~prev].max())
    return "%-9s N=%-4d cut width %d | max error by distance k=0..12: %s | farther: %.1e | L1 %.2e" % (
        var, n, width, " ".join("%.1e" % m for m, _ in prof), far, e.mean())


if __name__ == "__main__":
    J = [(v, n) for n in (64, 128) for v in ("c", "d1", "d1 nocut", "d1 cut6")]
    with mp.get_context("spawn").Pool(8, maxtasksperchild=1) as pool:
        for line in pool.imap(job, J, chunksize=1):
            print(line, flush=True)
