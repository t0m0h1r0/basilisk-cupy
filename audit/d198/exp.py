"""監修：design/198（ff7b249）の切り分け P1〜P5 をソルバーで実行する（#198）。
二層 Poiseuille（rho 1 / 1e-3、mu 1 / (1/55)、F = 1、界面は y = 0.5 の面の上、N = 32、静止から）。P1・P2・P5 は診断用の変更。
usage: PYTHONPATH=. python audit/d198/exp.py OUT.jsonl GROUP..."""
import os, sys, math, json, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import multiprocessing as mp
import numpy as np
warnings.filterwarnings("ignore")

N, J0, M = 32, 16, 8          # cells, first light row, seeded x mode


def run(job):
    warnings.filterwarnings("ignore")
    from basilisk_cupy import BoundaryConditions, CartesianGrid, CellField
    from basilisk_cupy.boundary import Dirichlet, Neumann, Periodic
    from basilisk_cupy.time.basilisk_centered import CenteredNS
    from cases import r0_parts as P

    c = dict(mod="base", dtn=0.29, t_end=2.0, seed=0.0, ratio=1000.0, mu2=1.0 / 55.0, offset=0.0, tol=1e-10, fixed=False)
    c.update(job)
    if c["fixed"]:       # no start-up ramp of dt (Basilisk timestep): dt = DT from the first step
        import basilisk_cupy.time.basilisk_centered as bcm
        import basilisk_cupy.time.stepping as tpm             # two_phase._cfl_dtmax imports timestep from here
        bcm.timestep = tpm.timestep = lambda uf, dtmax, cfl, clock: dtmax
    n, h = N, 1.0 / N
    rho = (1.0, 1.0 / c["ratio"])
    grid = CartesianGrid((n, n))
    ns = CenteredNS(grid, periodic=(0,), uf_normal={"bottom": 0.0, "top": 0.0},
                    tangential={"bottom": Dirichlet(0.0), "top": Dirichlet(0.0)}, tolerance=c["tol"], mu=1.0)
    ns.DT = c["dtn"] / n
    bc = BoundaryConditions()
    for side in (0, 1):
        bc.set((0, side), Periodic())
        bc.set((1, side), Neumann(0.0))
    f1 = np.clip((0.5 + c["offset"] * h - np.arange(n) * h) / h, 0.0, 1.0)
    f0 = np.tile(f1, (n, 1))
    xc = (np.arange(n) + 0.5) * h
    f0[:, J0] += c["seed"] * (1.0 + np.cos(2 * math.pi * M * xc))
    tp = P.two_phase(ns, CellField.from_interior(grid, f0.copy(), bc), rho, (1.0, c["mu2"]), {"tolerance": c["tol"]})
    ns.a_is_constant = False
    frozen = {}
    F = 1.0

    def force(s):
        al = frozen["alpha"] if c["mod"] == "P1" else s.alpha[0]
        s.a[0] = s.a[0] + F * al

    ns.on("acceleration", force)
    counts = {"p2_faces": 0, "p2_min": 10**9}

    if c["mod"] == "P2":       # interface faces between pure cells: mass-weighted mean of the two cell velocities
        def massw(s):
            f = np.asarray(tp.f.interior)
            v = np.asarray(s.u[1].interior)
            lo, hi = f[:, :-1], f[:, 1:]
            sel = (lo > 1 - 1e-6) & (hi < 1e-6)
            rl, rh = rho[0] * lo + rho[1] * (1 - lo), rho[0] * hi + rho[1] * (1 - hi)
            w = (rl * v[:, :-1] + rh * v[:, 1:]) / (rl + rh)
            uy = np.array(s.uf[1], copy=True)
            inner = uy[:, 1:-1]
            inner[sel] = w[sel] + s.clock.dt * np.asarray(s.a[1])[:, 1:-1][sel]
            s.uf[1] = uy
            counts["p2_min"] = min(counts["p2_min"], int(sel.sum()))

        ns.on("projection", massw, after=True)

    if c["mod"] == "P5":       # cell correction: force acceleration F / rho_cell instead of the face average
        orig_cg = ns.centered_gradient

        def cg():
            orig_cg()
            ax = np.asarray(ns.a[0])
            f = np.asarray(tp.f.interior)
            rc = rho[0] * f + rho[1] * (1 - f)
            ns.g[0].interior = np.asarray(ns.g[0].interior) - 0.5 * (ax[:-1, :] + ax[1:, :]) + F / rc
            ns.g.fill_ghosts()

        ns.centered_gradient = cg

    ns.start(events=[c["t_end"]])
    frozen["alpha"] = np.array(ns.alpha[0], copy=True)
    ph = np.exp(-2j * math.pi * M * xc)
    out = dict(c, t_first=None, step_first=None, uy_max=0.0, f_change=0.0, xdev_max=0.0, blew=None)
    hist, dts = [], []
    cflm = 0.0
    while ns.clock.t < c["t_end"] - 1e-12:
        try:
            ns.step()
        except Exception as exc:  # noqa: BLE001
            out["blew"] = repr(exc)[:80]
            break
        dts.append(float(ns.clock.dt))
        cflm = max(cflm, max(float(np.abs(np.asarray(ns.uf[a])).max()) for a in (0, 1)) * dts[-1] / h)
        u = np.asarray(ns.u[0].interior)
        v = np.asarray(ns.u[1].interior)
        f = np.asarray(tp.f.interior)
        dev = max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
        uy_face = np.asarray(ns.uf[1])[:, J0]
        spec = np.abs(np.fft.rfft(uy_face)) * 2 / n
        specf = np.abs(np.fft.rfft(f[:, J0])) * 2 / n
        hist.append((ns.clock.i, ns.clock.t, float(spec[M]), float(specf[M]), float(spec[1:].max()),
                     int(np.argmax(spec[1:]) + 1), float(specf[1:].max()), dev))
        out["xdev_max"] = max(out["xdev_max"], dev)
        out["uy_max"] = max(out["uy_max"], float(np.abs(v).max()))
        out["f_change"] = max(out["f_change"], float(np.abs(f - f0).max()))
        if out["t_first"] is None and dev > 1e-8:
            out["t_first"], out["step_first"] = round(ns.clock.t, 4), ns.clock.i
        if not np.isfinite(dev) or dev > 1.0 or out["f_change"] > 0.5:
            out["blew"] = "stopped at t=%.3f dev=%.2e" % (ns.clock.t, dev)
            break
    out.update(t=float(ns.clock.t), steps=ns.clock.i, dt_min=min(dts[:-1] or dts), dt_max=max(dts), cfl_max=cflm,
               hist=hist, p2_min_faces=counts["p2_min"] if c["mod"] == "P2" else None)
    return out


S = 1e-12
G = {
    "base": [dict(mod="base", dtn=d, seed=s, t_end=2.0) for d in (0.29, 0.1, 0.02) for s in (0.0, S)],
    "P1": [dict(mod="P1", dtn=d, seed=s) for d in (0.29, 0.1) for s in (0.0, S)],
    "P2": [dict(mod="P2", dtn=d, seed=s) for d in (0.29, 0.1, 0.02) for s in (0.0, S)],
    "P4": [dict(mod="base", dtn=0.29, seed=S, ratio=r) for r in (100.0, 300.0)],
    "P5": [dict(mod="P5", dtn=d, seed=s) for d in (0.1, 0.02) for s in (0.0, S)],
}
G["fixed"] = [dict(j, fixed=True) for k in ("base", "P1", "P2", "P4", "P5") for j in G[k]]
G["extra"] = [dict(mod="base", dtn=0.29, seed=S, ratio=10.0, fixed=True), dict(mod="base", dtn=0.29, seed=S, offset=0.3, fixed=True),
              dict(mod="base", dtn=0.1, seed=S, offset=0.3, fixed=True), dict(mod="P1", dtn=0.29, seed=S, t_end=8.0, fixed=True),
              dict(mod="P2", dtn=0.29, seed=S, t_end=8.0, fixed=True)]

G["extra_ramp"] = [dict(j, fixed=False) for j in G["extra"]]


if __name__ == "__main__":
    jobs = [j for g in sys.argv[2:] for j in G[g]]
    with mp.get_context("spawn").Pool(min(12, len(jobs)), maxtasksperchild=1) as pool, open(sys.argv[1], "a") as fh:
        for r in pool.imap_unordered(run, jobs):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            print({k: r[k] for k in ("mod", "dtn", "seed", "ratio", "t", "steps", "t_first", "step_first", "uy_max",
                                     "f_change", "xdev_max", "blew", "dt_min", "dt_max", "p2_min_faces", "fixed", "offset", "cfl_max")}, flush=True)
