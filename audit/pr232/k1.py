"""監修 PR #224：事象の行（d1、Taylor-Green + (1, 0.37)）を 1 ステップごとに記録する。
usage: PYTHONPATH=. python audit/pr224/k1.py"""
import os, math, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")
U = (1.0, 0.37)


def job(a):
    warnings.filterwarnings("ignore")
    name, gap = a
    from cases.r0_time179 import scheme
    from cases.r0_trials import events
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    n = 64
    x = (np.arange(n) + 0.5) / n
    X, Y = np.meshgrid(x, x, indexing="ij")
    s = math.sin(math.pi / n) / (math.pi / n)
    log = []
    last = {}

    def exact(t):
        return (U[0] + s * s * np.sin(2 * np.pi * (X - U[0] * t)) * np.cos(2 * np.pi * (Y - U[1] * t)),
                U[1] - s * s * np.cos(2 * np.pi * (X - U[0] * t)) * np.sin(2 * np.pi * (Y - U[1] * t)))

    with scheme(name, {}):
        orig = CenteredNS.step

        def step(self):
            orig(self)
            ue, ve = exact(self.clock.t)
            e = np.hypot(np.asarray(self.u[0].interior) - ue, np.asarray(self.u[1].interior) - ve)
            last["u"] = np.stack([np.array(self.u[0].interior), np.array(self.u[1].interior)])
            log.append((self.clock.i, self.clock.t, self.clock.dt, float(e.max()), float(np.sqrt((e * e).mean())), self.mgp.i, self.mgpf.i))

        CenteredNS.step = step
        try:
            r = events("base-lib", case="tg", gap=gap, n=n)
        finally:
            CenteredNS.step = orig
    return a, r["err_max"], log, last["u"]


if __name__ == "__main__":
    J = [(n, g) for n in ("d1", "c") for g in (None, 1e-3, 1e-7)]
    with mp.get_context("spawn").Pool(6, maxtasksperchild=1) as pool:
        out = {a: (m, l) for a, m, l in pool.map(job, J)}
    for name in ("d1", "c"):
        base = out[(name, None)]
        for g in (None, 1e-3, 1e-7):
            m, l = out[(name, g)]
            k = max(range(len(l)), key=lambda i: l[i][3])
            print("%-3s gap %-6s steps %d  err_max %.5e (x %.4f of no-event) at step %d t %.4f | end: max %.5e rms %.5e"
                  % (name, g, len(l), m, m / base[0], l[k][0], l[k][1], l[-1][3], l[-1][4]))
        for g in (1e-3, 1e-7):
            l = out[(name, g)][1]
            short = next(i for i in range(len(l)) if l[i][2] < 0.5 * l[i - 1][2] and i > 3)
            print("  %s gap %g around the short step: (step, t, dt, max err, rms err, mg p, mg pf)" % (name, g))
            for row in l[short - 3: short + 6]:
                print("    %3d t %.5f dt %.2e max %.4e rms %.4e mg %d %d" % row)
        l = base[1]
        i0 = next(i for i in range(len(l)) if l[i][1] >= 0.1 - 1e-9)
        print("  %s no event, around t = 0.1:" % name)
        for row in l[i0 - 2: i0 + 6]:
            print("    %3d t %.5f dt %.2e max %.4e rms %.4e mg %d %d" % row)
