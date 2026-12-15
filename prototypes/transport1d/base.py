"""#640 A-1 (B 7734054305, the user's instruction 152): a method-independent experiment base for 1-D periodic
transport. It MEASURES; it does not read orders into words (E's reading tool, E-1, is separate: measuring and reading
are kept apart). No library code is used or changed.

Problem   q_t + U q_x = 0 on the periodic [0, 1), U = 1, for the conserved triple Q = (rho, m, rho phi), m = rho u,
          phi a passive smooth scalar phi0 = sin(2 pi y) + 0.5 cos(4 pi y + 0.3) (y = x - x0): it carries the shape at
          every ratio (at ratio 1 rho and m are constant, so the orders are measured on rho phi / phi). The exact
          solution is the translate Q(x, t) = Q0(x - U t), and u stays U (a constant field).
Profiles  "smooth": rho0 = exp(c sin(2 pi (x - x0))), c = ln(ratio) / 2 (max / min = ratio) -- for orders;
          "band"  : rho0 = rho_in on [a, b) (a = 0.3 + x0, b = 0.6 + x0), 1 elsewhere, rho_in = ratio -- a two-phase
                    band with sharp interfaces, for conservation, the constant field and the node crossings.
          x0 = phase * h shifts the profile by a sub-cell phase (phase in [0, 1)).
Layouts   a method declares layout "cell" (the unknowns are cell averages over [i h, (i + 1) h]) or "node" (point values
          at x_i = i h); the initial values and the exact values compared against are taken in the same layout
          (cell averages exactly: the smooth profile by a 16-point Gauss rule per cell, the band by overlap lengths).
The mouth  a method object with
          .name, .layout in {"cell", "node"}, .rhs(Q, U, h) -> dQ/dt (Q: array (2, N)), .default_time ("ssprk3" | "rk4")
          The time integrator is the base's (so the same method can be run at several dt to separate the space and the
          time errors). A method that needs its own time stepping can provide .step(Q, U, h, dt) instead.
Runs      run(method, profile, ratio, N, dt_index, phase, t_end, measure) -> record; the step count n = round(t_end / dt)
          and dt = t_end / n exactly, the measure times hit step numbers exactly (checked with
          prototypes.time_alignment.check_time_alignment).
Measures  per measure time: the error of rho and of u = m / rho against the exact translate (L1, L2, Linf; for the band
          also in a window of 3h around each interface), the drift of mass sum(rho) h, momentum sum(m) h and kinetic
          energy sum(m^2 / rho) h / 2 relative to t = 0, the constant field max |u - U|; for the band, per crossing of a
          grid point (the interface passing x = k h; every crossing over the run) the window error at the last step
          before and the first step after; the mean / max |change| of the window error over crossing steps beside the
          same over the other steps (a crossing effect shows as the first larger than the second), their sums, and the
          window error after the first and after the last crossing (accumulation over the crossings).
          The invariant drifts are divided by the sum of the absolute values of the summands (not by the total).
"""
from __future__ import annotations

import math

import numpy as np

from prototypes import time_alignment as TA

U = 1.0
GAUSS = np.polynomial.legendre.leggauss(16)


def rho0(profile, ratio, x, x0):
    if profile == "smooth":
        c = math.log(ratio) / 2.0
        return np.exp(c * np.sin(2 * np.pi * (x - x0)))
    if profile == "band":
        a, b = 0.3 + x0, 0.6 + x0
        xm = np.mod(x - a, 1.0)
        return np.where(xm < (b - a), float(ratio), 1.0)
    raise ValueError(profile)


def phi0(y):
    return np.sin(2 * np.pi * y) + 0.5 * np.cos(4 * np.pi * y + 0.3)


def phi_prim(y):
    """an antiderivative of phi0."""
    return -np.cos(2 * np.pi * y) / (2 * np.pi) + 0.5 * np.sin(4 * np.pi * y + 0.3) / (4 * np.pi)


def band_cell_avg_rhophi(ratio, N, x0, shift):
    """exact cell averages of rho phi for the band (piecewise constant rho times phi0, exact antiderivative)."""
    h = 1.0 / N
    a = (0.3 + x0 + shift) % 1.0
    w = 0.3
    edges = np.arange(N + 1) * h
    s0 = x0 + shift
    tot = phi_prim(edges[1:] - s0) - phi_prim(edges[:-1] - s0)
    extra = np.zeros(N)
    for s in (a - 1.0, a, a + 1.0):
        lo = np.maximum(edges[:-1], s); hi = np.minimum(edges[1:], s + w)
        m = hi > lo
        extra[m] += phi_prim(hi[m] - s0) - phi_prim(lo[m] - s0)
    return (tot + (ratio - 1.0) * extra) / h


def band_cell_avg(ratio, N, x0, shift):
    """exact cell averages of the band translated by `shift` (overlap lengths, periodic)."""
    h = 1.0 / N
    a = (0.3 + x0 + shift) % 1.0
    w = 0.3
    edges = np.arange(N + 1) * h
    frac = np.zeros(N)
    for s in (a - 1.0, a, a + 1.0):
        lo, hi = s, s + w
        frac += np.clip(np.minimum(edges[1:], hi) - np.maximum(edges[:-1], lo), 0.0, None)
    frac /= h
    return 1.0 + (ratio - 1.0) * frac


def exact(profile, ratio, N, layout, x0, t):
    """the exact Q = (rho, m) at time t in the given layout."""
    h = 1.0 / N
    shift = U * t
    if layout == "node":
        x = np.arange(N) * h
        r = rho0(profile, ratio, x - shift, x0)
        rp = r * phi0(x - shift - x0)
    elif profile == "band":
        r = band_cell_avg(ratio, N, x0, shift)
        rp = band_cell_avg_rhophi(ratio, N, x0, shift)
    else:
        g, w = GAUSS
        xi = (np.arange(N)[:, None] + 0.5 * (g[None, :] + 1.0)) * h
        r = (rho0(profile, ratio, xi - shift, x0) * w[None, :]).sum(axis=1) / 2.0
        rp = (rho0(profile, ratio, xi - shift, x0) * phi0(xi - shift - x0) * w[None, :]).sum(axis=1) / 2.0
    return np.vstack([r, U * r, rp])


def _ssprk3(f, Q, dt):
    q1 = Q + dt * f(Q)
    q2 = 0.75 * Q + 0.25 * (q1 + dt * f(q1))
    return Q / 3.0 + 2.0 / 3.0 * (q2 + dt * f(q2))


def _rk4(f, Q, dt):
    k1 = f(Q); k2 = f(Q + 0.5 * dt * k1); k3 = f(Q + 0.5 * dt * k2); k4 = f(Q + dt * k3)
    return Q + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


TIME = {"ssprk3": _ssprk3, "rk4": _rk4}


def window(N, centre, width):
    """indices within `width` (periodic distance) of `centre`."""
    x = (np.arange(N) + 0.5) / N
    d = np.abs((x - centre + 0.5) % 1.0 - 0.5)
    return d <= width


def errors(Q, Qe):
    r, re = Q[0], Qe[0]
    u, ue = Q[1] / Q[0], Qe[1] / Qe[0]
    out = {}
    for name, a, b in (("rho", r, re), ("u", u, ue), ("rhophi", Q[2], Qe[2]), ("phi", Q[2] / Q[0], Qe[2] / Qe[0])):
        e = np.abs(a - b)
        out[name] = {"L1": float(e.mean()), "L2": float(np.sqrt((e ** 2).mean())), "Linf": float(e.max())}
    return out


def invariants(Q, h):
    r, m, rp = Q
    return {"mass": float(r.sum() * h), "momentum": float(m.sum() * h), "energy": float((m * m / r).sum() * h / 2),
            "scalar": float(rp.sum() * h)}


def scales(Q, h):
    """the size of each invariant's summand (the sum of absolute values): the drift is divided by it (the scalar's
    total can be ~0 while its summands are O(1))."""
    r, m, rp = Q
    return {"mass": float(np.abs(r).sum() * h), "momentum": float(np.abs(m).sum() * h),
            "energy": float((m * m / r).sum() * h / 2), "scalar": float(np.abs(rp).sum() * h)}


def run(method, profile, ratio, N, dt, phase, t_end, measure, time_form=None):
    """one run. dt: the requested step (the actual dt = t_end / round(t_end / dt)); measure: list of times."""
    h = 1.0 / N
    x0 = phase * h
    n = max(1, int(round(t_end / dt)))
    dt = t_end / n
    msteps = [int(round(t / dt)) for t in measure]
    tf = time_form or method.default_time
    if hasattr(method, "step"):
        stepper = lambda Q: method.step(Q, U, h, dt)
    else:
        f = lambda Q: method.rhs(Q, U, h)
        stepper = lambda Q: TIME[tf](f, Q, dt)
    Q = exact(profile, ratio, N, method.layout, x0, 0.0)
    inv0 = invariants(Q, h)
    sc0 = scales(Q, h)
    rec = {"method": method.name, "layout": method.layout, "time": tf, "profile": profile, "ratio": ratio, "N": N,
           "dt": dt, "steps": n, "phase": phase, "t_end": t_end, "measure": []}
    track = profile == "band"
    if track:
        a0 = 0.3 + x0
        edges = (a0, a0 + 0.3)
        crossings = []
        prev_err = None
        other_changes = []
    for k in range(1, n + 1):
        Q = stepper(Q)
        t = k * dt
        if track:
            Qe = exact(profile, ratio, N, method.layout, x0, t)
            werr = []
            for e0 in edges:
                c = (e0 + U * t) % 1.0
                wi = window(N, c, 3 * h)
                werr.append(float(np.abs(Q[0][wi] - Qe[0][wi]).max()))
            # a crossing of a grid point x = j h by either interface during this step
            for ie, e0 in enumerate(edges):
                p0, p1 = (e0 + U * (t - dt)) / h, (e0 + U * t) / h
                if prev_err is None:
                    continue
                if math.floor(p1) > math.floor(p0):
                    crossings.append({"step": k, "interface": ie, "before": prev_err[ie], "after": werr[ie]})
                else:
                    other_changes.append(werr[ie] - prev_err[ie])
            prev_err = werr
        if k in msteps:
            Qe = exact(profile, ratio, N, method.layout, x0, t)
            inv = invariants(Q, h)
            rec["measure"].append({
                "t": t, "step": k, "err": errors(Q, Qe),
                "drift": {key: (inv[key] - inv0[key]) / sc0[key] for key in inv},
                "const_u": float(np.abs(Q[1] / Q[0] - U).max())})
    if track:
        jumps = np.array([c["after"] - c["before"] for c in crossings])
        oth = np.array(other_changes)
        rec["crossings"] = {"count": len(crossings), "list": crossings,
                            # the change of the window error over a crossing step, beside the same over the other steps
                            "cross_mean_abs": float(np.abs(jumps).mean()) if len(jumps) else 0.0,
                            "cross_max_abs": float(np.abs(jumps).max()) if len(jumps) else 0.0,
                            "other_mean_abs": float(np.abs(oth).mean()) if len(oth) else 0.0,
                            "other_max_abs": float(np.abs(oth).max()) if len(oth) else 0.0,
                            "cross_sum": float(jumps.sum()) if len(jumps) else 0.0,
                            "other_sum": float(oth.sum()) if len(oth) else 0.0,
                            "first_after": crossings[0]["after"] if crossings else None,
                            "last_after": crossings[-1]["after"] if crossings else None}
    rec["time_alignment"] = TA.check_time_alignment(
        [TA.time_dict(n, dt, 0.0, msteps)], {"t_end": t_end, "t_measure": list(measure)})["status"]
    rec["Q_end"] = Q
    return rec


def separate(recs, comp=2):
    """space / time separation from the three runs of one (method, profile, ratio, N, phase) at dt, dt/2, dt/4 (same
    t_end, same measure times), on the component comp (2 = rho phi): p_t = log2(|Q1 - Q2| / |Q2 - Q3|) (max norm),
    the extrapolated q_s = q3 + (q3 - q2) / (2^p_t - 1), its error against the exact (the space error e_s), and the
    extrapolation check: the difference of the two extrapolations (from (1,2) and from (2,3)) relative to e_s.
    Measured, not read. None where the differences vanish."""
    r1, r2, r3 = (r["Q_end"][comp] for r in recs)
    d12, d23 = np.abs(r1 - r2).max(), np.abs(r2 - r3).max()
    if d23 == 0 or d12 == 0:
        return {"p_t": None, "e_s": None, "extrap_check": None}
    pt = math.log2(d12 / d23)
    fac = 2.0 ** pt - 1.0
    rs = r3 + (r3 - r2) / fac
    rs12 = r2 + (r2 - r1) / fac
    m = recs[0]
    N = m["N"]
    meth_layout = m["layout"]
    re = exact(m["profile"], m["ratio"], N, meth_layout, m["phase"] / N, m["t_end"])[comp]
    es = np.abs(rs - re)
    return {"p_t": pt, "e_s": {"L1": float(es.mean()), "L2": float(np.sqrt((es ** 2).mean())), "Linf": float(es.max())},
            "extrap_check": float(np.abs(rs - rs12).max() / max(es.max(), 1e-300)),
            "e_dt_finest": float(np.abs(r3 - re).max())}
