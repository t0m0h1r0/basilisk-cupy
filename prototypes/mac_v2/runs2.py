"""#319 V-2 (design/319 12.3): the translating-layer runs and the layered flows against the exact solutions.

  w1   design/168 3's n = (0, 1) with the boost (cases.r0_shear.Shear: rho (1, 1e-3), mu (1e-2, 1e-2/55), the heavy
       layer [0.25, 0.75), U = (1, 0.37)), to T = 1 / 0.37; per step max|q_y - U_y| (and the tangential error at the
       samples). dt = 0.25 h (A's choice, sent to D).
  w2   periodic, the heavy layer [0.3 + 0.3 h, 0.7 + 0.3 h) ("cell") or [0.25, 0.75) ("face"), ratio 1000, uniform U;
       inviscid or viscous (mu 1e-2, 1e-2/55); per step max|q - U|, phase mass, total momentum, divergence.
  w3   R10's Couette / Poiseuille between walls (x periodic), against the exact unsteady face averages.
  w4m  a periodic band moving with u_y = V, driven along x by F = 1 minus its mass-weighted mean (the total momentum
       kept at 0; A's choice). Per step: x-uniformity, f's Fourier amplitudes (m = 5..8), max|q^{n+1} - q^n|.
"""

from __future__ import annotations

import math
import time

import numpy as np

from prototypes.mac_v2.s1 import S1TwoPhase
from prototypes.mac_v2.tp import TwoPhaseGrid


def _nsteps(t_end, dt):
    """design/319 12 (PR #363): n = ceil(t_end / dt), dt fixed (the last step not shortened); a ratio within 1e-9
    (relative) of an integer is that integer (C's note)."""
    x = t_end / dt
    k = round(x)
    return int(k) if abs(x - k) <= 1e-9 * max(1.0, abs(x)) else int(math.ceil(x))


def _band(n, lo, hi):
    h = 1.0 / n
    f = np.zeros((n, n))
    for j in range(n):
        a, b = j * h, (j + 1) * h
        f[:, j] = max(0.0, min(b, hi) - max(a, lo)) / h
    return f


def _record(g, I, extra):
    st = g.stats
    return dict(extra, stage_outer_max=max(st["stage_outer"]) if st["stage_outer"] else 0,
                stage_outer_mean=float(np.mean(st["stage_outer"])) if st["stage_outer"] else 0.0,
                stage_inner_mean=float(np.mean(st["stage_inner"])) if st["stage_inner"] else 0.0,
                poisson_iterations=st["poisson_iterations"], poisson_calls=st["poisson_calls"],
                poisson_seconds=st["poisson_seconds"], inner_seconds=st["inner_seconds"],
                margin_min=min((r["margin_min"] for r in I.T.records), default=None),
                W_min=min((r.get("W_min", np.inf) for r in I.T.records), default=None),
                step_seconds_mean=float(np.mean(I.step_seconds)) if I.step_seconds else None)


def _loop(g, I, f, u, v, dt, steps, measure, stop_dev=1.0):
    series, blew = [], None
    try:
        for s in range(steps):
            f, u, v = I.step(f, u, v, s * dt, dt)
            m = measure(f, u, v, (s + 1) * dt)
            series.append(m)
            if not all(np.isfinite(x) for x in m if isinstance(x, float)) or m[1] > stop_dev:
                blew = "stopped at t = %.4f" % ((s + 1) * dt)
                break
    except RuntimeError as exc:
        blew = "solver: " + repr(exc)[:150]
    return f, u, v, series, blew


def w1(n=32, tol=1e-10):
    from cases.r0_shear import MU, RHO, Shear

    ex = Shear(n=(0, 1), U=(1.0, 0.37))
    T = ex.period()
    g = TwoPhaseGrid(n, "periodic", rho=RHO, mu=MU)
    f = ex.fraction_cells(n, 0.0)
    u0, v0 = ex.velocity_cells(n, 0.0)
    u, v = np.array(u0, float), np.array(v0, float)
    h = 1.0 / n
    dt = 0.25 * h
    steps = _nsteps(T, dt)
    I = S1TwoPhase(g, tol=tol, uref=1.0)
    m0, uy = f.sum(), 0.37                                   # design/168: the phase mass |sum f(t) - sum f(0)| / sum f(0)
    mu0, mv0 = g.face_mass(f)
    P0 = np.array([(mu0 * u).sum(), (mv0 * v).sum()])

    def measure(f, u, v, t):
        mu_, mv = g.face_mass(f)
        P = np.array([(mu_ * u).sum(), (mv * v).sum()])
        return (t, float(np.abs(v - uy).max()), float(abs(f.sum() - m0) / m0),
                g.h * float(np.abs(g.div(u, v)).max()), float(np.abs(P - P0).max() / np.abs(P0).max()))
    t0 = time.time()
    f, u, v, series, blew = _loop(g, I, f, u, v, dt, steps, measure)
    return _record(g, I, {"row": "W1", "n": n, "tol": tol, "T": T, "dt": dt, "steps": len(series), "blew": blew,
                          "steps_planned": steps,
                          "series": series[:: max(1, len(series) // 2000)], "dev_max": max(s[1] for s in series),
                          "mass_max": max(s[2] for s in series), "div_max": max(s[3] for s in series),
                          "momentum_max": max(s[4] for s in series), "seconds": time.time() - t0})


def w2(n=32, layer="cell", U=(1.0, 0.0), viscous=False, dt_rule="0.25h", cfl=None, t_end=10.0, tol=1e-10, row="W2"):
    h = 1.0 / n
    lo, hi = (0.3 + 0.3 * h, 0.7 + 0.3 * h) if layer == "cell" else (0.25, 0.75)
    mu = (1e-2, 1e-2 / 55.0) if viscous else (0.0, 0.0)
    g = TwoPhaseGrid(n, "periodic", rho=(1.0, 1e-3), mu=mu)
    f = _band(n, lo, hi)
    u, v = g.zeros()
    u += U[0]
    v += U[1]
    dt = 0.25 * h if dt_rule == "0.25h" else cfl * h / max(abs(U[0]), abs(U[1]))
    steps = _nsteps(t_end, dt)
    I = S1TwoPhase(g, tol=tol, uref=1.0)
    m0 = f.sum()                                              # the phase mass (design/168)
    mu0, mv0 = g.face_mass(f)
    P0 = np.array([(mu0 * u).sum(), (mv0 * v).sum()])

    def measure(f, u, v, t):
        mu_, mv = g.face_mass(f)
        P = np.array([(mu_ * u).sum(), (mv * v).sum()])
        return (t, float(max(np.abs(u - U[0]).max(), np.abs(v - U[1]).max())),
                float(abs(f.sum() - m0) / m0), float(np.abs(P - P0).max() / max(np.abs(P0).max(), 1e-300)),
                g.h * float(np.abs(g.div(u, v)).max()))
    t0 = time.time()
    f, u, v, series, blew = _loop(g, I, f, u, v, dt, steps, measure)
    return _record(g, I, {"row": row, "n": n, "layer": layer, "U": list(U), "viscous": viscous, "cfl": cfl, "dt": dt,
                          "steps_planned": steps,
                          "t_end": t_end, "tol": tol, "steps": len(series), "blew": blew,
                          "series": series[:: max(1, len(series) // 2000)] if row == "W2" else series,
                          "dev_max": max(s[1] for s in series), "mass_max": max(s[2] for s in series),
                          "momentum_max": max(s[3] for s in series), "div_max": max(s[4] for s in series),
                          "seconds": time.time() - t0})


def w3(kind="couette", n=16, ratio=(1000.0, 55.0), position="face", shear="harmonic_line", fractions=(0.25, 0.5, 1.0),
       tol=1e-10):
    from cases.r0_layers_exact import Layers

    h = 1.0 / n
    yi = 0.5 + {"face": 0.0, "centre": 0.5, "0.3h": 0.3}[position] * h
    rho, mu = (1.0, 1.0 / ratio[0]), (1.0, 1.0 / ratio[1])
    ex = Layers(kind, yi, rho=rho, mu=mu, drive="force")
    g = TwoPhaseGrid(n, "walls", rho=rho, mu=mu, wall_u=(-0.5, 0.5) if kind == "couette" else (0.0, 0.0), shear=shear)
    f = np.tile(np.clip((yi - np.arange(n) * h) / h, 0.0, 1.0), (n, 1))
    force = (lambda t: (np.ones((n, n)), np.zeros((n, n + 1)))) if kind == "poiseuille" else None
    I = S1TwoPhase(g, force=force, tol=tol, uref=1.0)
    dt = 0.069 / n
    u, v = g.zeros()
    out, t, steps, blew, xun, divm = [], 0.0, 0, None, 0.0, 0.0
    planned = _nsteps(fractions[-1] * ex.slowest_time(), dt)
    t0 = time.time()
    try:
        for fr in fractions:
            target = _nsteps(fr * ex.slowest_time(), dt)   # PR #363
            while steps < target:
                f, u, v = I.step(f, u, v, steps * dt, dt)
                steps += 1
                xun = max(xun, float(np.abs(u - u.mean(0)).max()), float(np.abs(v).max()))
                divm = max(divm, g.h * float(np.abs(g.div(u, v)).max()))
                if not np.isfinite(u).all():
                    raise RuntimeError("non-finite")
            t = steps * dt
            ue = ex.cell_averages(n, t)
            e = u - ue[None, :]
            out.append({"fraction": fr, "t": t, "max": float(np.abs(e).max()), "L2": float(np.sqrt((e ** 2).mean()))})
    except RuntimeError as exc:
        blew = repr(exc)[:150]
    return _record(g, I, {"row": "W3", "kind": kind, "n": n, "ratio": list(ratio), "position": position, "shear": shear,
                          "yi": yi, "tau": ex.slowest_time(), "dt": dt, "steps": steps, "steps_planned": planned,
                          "blew": blew, "errors": out, "div_max": divm,
                          "x_uniformity": xun, "seconds": time.time() - t0})


def w4m(n=32, V=0.1, t_end=20.0, dtn=0.098, seed=0.0, tol=1e-10):
    h = 1.0 / n
    rho, mu = (1.0, 1e-3), (1.0, 1.0 / 55.0)
    g = TwoPhaseGrid(n, "periodic", rho=rho, mu=mu)
    f = _band(n, 0.25, 0.75)
    j0 = int(0.75 / h) - 1
    xc = (np.arange(n) + 0.5) * h
    f[:, j0] += seed * (1.0 + np.cos(2 * math.pi * 8 * xc))

    def force(t):
        return np.ones((n, n)), np.zeros((n, n))

    class Driven(S1TwoPhase):
        def _F(self, t):                                   # F minus its mass-weighted mean: total momentum kept 0
            mu_, _ = g.face_mass(self._f)
            c = g.V * n * n / mu_.sum()                    # V F - m_F c with c = sum V F / sum m_F (F = 1)
            return 1.0 - mu_ * c / g.V, np.zeros((n, n))
    I = Driven(g, force=force, tol=tol, uref=1.0)
    u, v = g.zeros()
    v += V
    dt = dtn / n
    steps = _nsteps(t_end, dt)                  # PR #363: ceil, dt fixed

    def measure(f, u, v, t):
        amps = np.abs(np.fft.rfft(f.mean(1) * 0 + f[:, j0]))[5:9] * 2 / n
        return (t, max(float(np.abs(u - u.mean(0)).max()), float(np.abs(v - v.mean(0)).max())),
                float(np.abs(f - f.mean(0)).max()), [float(a) for a in amps])
    prev = {"u": u.copy()}
    jumps = []
    series, blew = [], None
    t0 = time.time()
    try:
        for s in range(steps):
            I._f = f
            f, u, v = I.step(f, u, v, s * dt, dt)
            jumps.append(float(np.abs(u - prev["u"]).max()))
            prev["u"] = u.copy()
            series.append(measure(f, u, v, (s + 1) * dt))
            if not np.isfinite(series[-1][1]) or series[-1][1] > 1.0:
                blew = "stopped at t = %.4f" % ((s + 1) * dt)
                break
    except RuntimeError as exc:
        blew = "solver: " + repr(exc)[:150]
    k = max(1, len(series) // 2000)
    return _record(g, I, {"row": "W4m", "n": n, "V": V, "dt": dt, "t_end": t_end, "seed": seed, "steps": len(series),
                          "blew": blew, "series": series[::k], "jumps": jumps[::k], "seconds": time.time() - t0})
