"""#640 / #145 T4 = R4 (B 7777754281, note 174 section 10.4): the interface resonance of the error, measured on the
stage-2 LINEAR comparison model (s2.py, unchanged; NOT CCD). In the frame moving with the interfaces:
  T_cycle(phi)  the error map over one cell passage, t0 = phi h -> t0 + h (the model's own RK4 step rule, steps cut at
                the crossings and at t0, t0 + h, as in a run measured at every cycle), on the point values w;
  S             the one-cell shift (slot i at t0 <-> the slot at t0 + h whose position is x_i + h, same label kind);
  P = S^-1 T    so that E_{k+1} = P E_k + b_k with E_k the point error at t_k = t0 + k h and
  b_k = S^-1 T u_ex(t_k) - u_ex(t_k + h) the injection of cycle k (in the moving frame).
Reported per (N, r, phi): the tool row |E_{k+1} - (P E_k + b_k)| against a real run measured at every t_k; the
spectrum of P (max |lambda|, the eigenvalue 1 of the conserved functional 1^T K, the modes with |1 - lambda| <=
1/n_cyc = "resonant over the run"); ||P^n||_inf for n = n_cyc; per cycle ||b_k||_inf and its resonant part
||Pi_res b_k||_inf (Pi_res = the spectral projector onto the resonant modes); the accumulated prediction
sum_k P^(n-1-k) b_k (exact by linearity) split into its resonant and other parts; the actual L_inf error.
Usage: OMP_NUM_THREADS=1 python -m prototypes.transport1d.r4_resonance <out.json> [N,...] [r,...] [phi,...] [t_end]"""
import copy
import json
import math
import sys
import time

import numpy as np

from prototypes.transport1d import s2

U = s2.U


def propagate(m, t0, t1):
    """advance m (state q at t0, j consistent with t0) to t1 with the run's step rule; steps cut at the crossings in
    (t0, t1] and at t1. Returns the step count."""
    ev = [(tc, k) for tc, k in m.crossing_times(float(t1)) if tc > t0 + 1e-15 and tc <= t1 + 1e-15] + [(t1, None)]
    ev.sort(key=lambda e: (e[0], 0 if e[1] is not None else 1))
    t, h, n = t0, m.h, 0
    for te, k in ev:
        while te - t > 1e-15:
            dt = min(m.c1 * h / U, m.c2 / m.sigma_hat(t))
            dt = min(dt, te - t)
            q = m.q; f = m.rhs
            k1 = f(t, q); k2 = f(t + dt / 2, q + dt / 2 * k1); k3 = f(t + dt / 2, q + dt / 2 * k2); k4 = f(t + dt, q + dt * k3)
            m.q = q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += dt; n += 1
        t = te
        if k is not None:
            m.t = t
            m.do_crossing(k)
    m.t = t1
    return n


def w_of(m, t):
    K = m.assemble(t)[0]
    return m.solve(K, m.q)


def set_w(m, t, w):
    K = m.assemble(t)[0]
    m.q = m.matvec(K, np.asarray(w, dtype=m.dt_))


def shift_map(m0, t0, m1, t1, h):
    """sigma[i] = the slot at t1 of the point whose position is x_i(t0) + h (same kind)."""
    l0, l1 = m0.order(), m1.order()
    x0, x1 = np.mod(m0.positions(t0, l0), 1.0), np.mod(m1.positions(t1, l1), 1.0)
    sig = []
    for i, (kind, idx) in enumerate(l0):
        target = (x0[i] + h) % 1.0
        cand = [j for j, lb in enumerate(l1) if lb[0] == kind and (kind == "n" or lb[1] == idx)
                and abs(((x1[j] - target) + 0.5) % 1.0 - 0.5) < 1e-9]
        assert len(cand) == 1, (i, l0[i], cand)
        sig.append(cand[0])
    return np.array(sig)


def one(N, r, phi, t_end):
    t_start = time.time()
    base = s2.Model(N, r, 0.37, 0.62)
    h = float(base.h)
    t0 = phi * h
    base.run(t0, [t0])                                       # the configuration (j, q) at t0
    M = len(base.order())
    # T_cycle column by column (point values in, point values out)
    T = np.empty((M, M))
    steps = None
    for c in range(M):
        m = copy.deepcopy(base)
        e = np.zeros(M); e[c] = 1.0
        set_w(m, t0, e)
        steps = propagate(m, t0, t0 + h)
        T[:, c] = w_of(m, t0 + h)
    m1 = copy.deepcopy(base); propagate(m1, t0, t0 + h)
    sig = shift_map(base, t0, m1, t0 + h, h)
    P = T[sig, :]
    lam, V = np.linalg.eig(P)
    Wl = np.linalg.inv(V)                                    # rows: the left eigenvectors with w_i^T v_j = delta_ij
    n_cyc = int(round((t_end - t0) / h))
    res = np.abs(1 - lam) <= 1.0 / n_cyc
    Pi_res = (V[:, res] @ Wl[res, :]).real
    Pn = np.linalg.matrix_power(P, n_cyc)
    # the conserved functional: 1^T K(t0) (momentum) -> eigenvalue 1 exactly?
    K0 = base.assemble(t0)[0]
    wmom = base.matvec(K0, np.ones(M))
    mom_defect = float(np.abs(wmom @ P - wmom).max() / np.abs(wmom).max())
    # the real run measured at every cycle, and the injections
    real = s2.Model(N, r, 0.37, 0.62)
    times = [t0 + k * h for k in range(n_cyc + 1)]
    E, X = [], []

    def onm(mm, t):
        s = mm.snapshot(t)
        E.append(np.asarray(s["e"], dtype=float)); X.append(np.asarray(s["x"], dtype=float))
    real.run(times[-1], times, on_measure=onm)
    # injection b_k: one cycle from the exact values at t_k (state copied from the real run's j at t_k)
    # everything in the frame moving with the interfaces, indexed by the slots at t0: slot i <-> the point at x_i + k h
    tool, b_inf, bres_inf, acc, acc_res = 0.0, [], [], np.zeros(M), np.zeros(M)
    walker = copy.deepcopy(base)
    sig_k = np.arange(M)                                     # k = 0: identity
    Emov = [E[0]]
    for k in range(n_cyc):
        tk = times[k]
        mk = copy.deepcopy(walker)                           # the configuration at t_k (j), any state
        xk = np.mod(mk.positions(tk), 1.0)
        set_w(mk, tk, s2.u0(np.mod(xk - U * tk, 1.0)))
        propagate(mk, tk, tk + h)
        x1 = np.mod(mk.positions(tk + h), 1.0)
        bk_full = w_of(mk, tk + h) - s2.u0(np.mod(x1 - U * (tk + h), 1.0))
        propagate(walker, tk, tk + h)                        # keep j in step
        sig_next = shift_map(base, t0, walker, tk + h, (k + 1) * h)
        bk = bk_full[sig_next]
        Emov.append(E[k + 1][sig_next])
        b_inf.append(float(np.abs(bk).max())); bres_inf.append(float(np.abs(Pi_res @ bk).max()))
        tool = max(tool, float(np.abs(P @ Emov[k] + bk - Emov[k + 1]).max()))
        acc = P @ acc + bk
        acc_res = P @ acc_res + Pi_res @ bk
    pn_e0 = float(np.abs(Pn @ Emov[0]).max())
    # per mode: b = V c, the accumulated sum_j P^j b = V (g * c), g_i = sum_{j<n} lambda_i^j; the localisation of v_i =
    # the share of |v_i|^2 on the points within 2 cells of an interface (in the frame at t0)
    x0 = np.mod(base.positions(t0), 1.0)
    Xi = np.mod(base.X0 + U * t0, 1.0)
    dist = np.min([np.abs((x0 - X + 0.5) % 1.0 - 0.5) for X in Xi], axis=0) / h
    near = dist <= 2.0
    cb = Wl @ bk                                             # b is the same every cycle (the exact field is stationary)
    g = np.array([n_cyc if abs(z - 1) < 1e-14 else (1 - z ** n_cyc) / (1 - z) for z in lam])
    vinf = np.abs(V).max(axis=0)
    loc = (np.abs(V[near, :]) ** 2).sum(axis=0) / (np.abs(V) ** 2).sum(axis=0)
    contrib = np.abs(cb * g) * vinf
    top = np.argsort(-contrib)[:6]
    Aloc = (V[:, loc > 0.5] @ (g * cb)[loc > 0.5]).real
    Asmo = (V[:, loc <= 0.5] @ (g * cb)[loc <= 0.5]).real
    modes = {"top": [{"lam": [float(lam[i].real), float(lam[i].imag)], "loc": float(loc[i]), "c_inf": float(abs(cb[i]) * vinf[i]),
                      "g_abs": float(abs(g[i])), "contrib": float(contrib[i])} for i in top],
             "acc_loc_inf": float(np.abs(Aloc).max()), "acc_smooth_inf": float(np.abs(Asmo).max()),
             "n_loc": int((loc > 0.5).sum()),
             "loc_modes": sorted([{"lam_abs": float(abs(lam[i])), "arg_over_2pi": float(np.angle(lam[i]) / (2 * np.pi)),
                                   "c_inf": float(abs(cb[i]) * vinf[i]), "loc": float(loc[i])} for i in np.where(loc > 0.5)[0]],
                                 key=lambda d: -d["c_inf"])[:6]}
    out = {"N": N, "r": r, "phi": phi, "t0": t0, "t_end": times[-1], "n_cyc": n_cyc, "M": M, "steps_per_cycle": steps,
           "tool_row_max": tool, "E0_inf": float(np.abs(E[0]).max()), "E_final_inf": float(np.abs(E[-1]).max()),
           "pred_from_b_inf": float(np.abs(acc).max()), "Pn_E0_inf": pn_e0,
           "pred_total_vs_final": float(np.abs(Pn @ Emov[0] + acc - Emov[-1]).max()), "pred_res_inf": float(np.abs(acc_res).max()),
           "lam_max_abs": float(np.abs(lam).max()), "n_res": int(res.sum()),
           "lam_res": sorted([[float(z.real), float(z.imag)] for z in lam[res]], key=lambda z: -abs(complex(*z))),
           "lam_near1": sorted([[float(z.real), float(z.imag)] for z in lam], key=lambda z: abs(complex(*z) - 1))[:6],
           "Pn_inf": float(np.abs(Pn).sum(axis=1).max()), "P_inf": float(np.abs(P).sum(axis=1).max()),
           "Pi_res_inf": float(np.abs(Pi_res).sum(axis=1).max()), "cond_V": float(np.linalg.cond(V)),
           "mom_left_eig_defect": mom_defect, "b_inf": b_inf, "b_res_inf": bres_inf,
           "modes": modes, "seconds": time.time() - t_start}
    return out


if __name__ == "__main__":
    outp = sys.argv[1]
    Ns = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [32, 64, 128]
    rs = [float(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 1000]
    phis = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.13, 0.61]
    tend = float(sys.argv[5]) if len(sys.argv) > 5 else 0.125
    res = {"model": "s2 (stage 2, linear; NOT CCD)", "runs": []}
    for r in rs:
        for phi in phis:
            for N in Ns:
                res["runs"].append(one(N, r, phi, tend))
                json.dump(res, open(outp, "w"), separators=(",", ":"))
