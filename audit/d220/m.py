"""監修：design/198 の 7.5 節の M1・M2（#220、819ce01）。M1 は audit/d198 の exp.py の配置（固定の時間刻み、種）。
usage: PYTHONPATH=. python audit/d220/m.py OUT.jsonl"""
import os, sys, math, json, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def m1(job):
    import exp
    r = exp.run(job)
    r["case"] = "M1"
    return r


def m2(job):
    warnings.filterwarnings("ignore")
    import basilisk_cupy.time.basilisk_centered as bcm
    import basilisk_cupy.time.stepping as st
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_parts as P

    bcm.timestep = st.timestep = lambda uf, dtmax, cfl, clock: dtmax
    n, h = 32, 1.0 / 32
    V, dtn, T = job["V"], job.get("dtn", 0.1), job.get("t_end", 4.0)
    rho = (1.0, 1e-3)
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0, 1), tolerance=1e-10, mu=1.0)
    ns.DT = dtn / n
    xc = (np.arange(n) + 0.5) * h
    top = 0.75 + job.get("shift", 0.0) * h + job["amp"] * np.cos(2 * math.pi * 8 * xc)
    bot = 0.25 + job.get("shift", 0.0) * h
    yb = np.arange(n) * h
    f0 = np.clip((np.minimum(yb[None, :] + h, top[:, None]) - np.maximum(yb[None, :], bot)) / h, 0.0, 1.0)
    tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), BoundaryConditions.periodic(2)), rho, (1.0, 1.0 / 55.0),
                     {"tolerance": 1e-10})
    ns.a_is_constant = False
    rbar = 0.5 * (rho[0] + rho[1])

    def force(s):
        s.a[0] = s.a[0] + 1.0 * s.alpha[0] - 1.0 / rbar

    ns.on("acceleration", force)
    ns.u[1].interior = V + 0.0 * f0
    ns.start(events=[T])
    hist, blew = [], None
    while ns.clock.t < T - 1e-12:
        try:
            ns.step()
        except Exception as exc:  # noqa: BLE001
            blew = repr(exc)[:80]
            break
        u = np.asarray(ns.u[0].interior)
        v = np.asarray(ns.u[1].interior)
        f = np.asarray(tp.f.interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v - v.mean(0)).max()))
        spec = np.abs(np.fft.rfft(f, axis=0)) * 2 / n
        hist.append((ns.clock.i, ns.clock.t, dev, float(spec[5:9].max()), float(spec[1:].max()), float(v.mean()),
                     float(np.abs(u).max())))
        if not np.isfinite(dev) or dev > 1.0:
            blew = "stopped at t=%.3f dev=%.1e" % (ns.clock.t, dev)
            break
    return dict(job, case="M2", hist=hist, blew=blew, mass=float(abs(np.asarray(tp.f.interior).sum() - f0.sum()) / f0.sum()))


def run(a):
    kind, job = a
    return (m1 if kind == "M1" else m2)(job)


S = 1e-12
J = [("M1", dict(mod="base", dtn=0.1, seed=S, offset=o, fixed=True)) for o in (0.0, 0.001, 0.01)]
J += [("M2", dict(V=0.0, amp=1e-9)), ("M2", dict(V=0.1, amp=1e-9)),
      ("M2", dict(V=0.1, amp=1e-9, t_end=8.0)), ("M2", dict(V=0.0, amp=1e-9, shift=0.3))]

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(7, maxtasksperchild=1) as pool, open(sys.argv[1], "a") as fh:
        for r in pool.imap_unordered(run, J):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print(r["case"], {k: r.get(k) for k in ("offset", "V", "shift", "t_end", "blew")}, flush=True)
