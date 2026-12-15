"""#640 stage 2 (B "流してよい" 7734340684; D's spec design/640_s2_numerical_model_spec.md at 3de720b; E's lines
7734206975 and 7734360084). The 2nd-order COMPARISON model: linear interpolation and the integral-type mass.
NOT CCD (D: the interior operator is a scalar compact difference of Pade type). Results are not CCD results.
Implemented here from D's text, not from D's scripts; the library is not used or changed. The model is the spec's.

Points   the N nodes x_j = j h and two interface points X_1(t) = X_1(0) + U t, X_2(t) = X_1(t) + W_N (periodic),
         X_1(0) = 0.25 + phi h, W_N = (m_N + psi) h, m_N = round(0.35 N - psi). Each interface k lives in a cell
         [j_k h, (j_k + 1) h] at offset s_k(t) in [0, h]; the points in position order make the elements (N + 2,
         periodic). Element density rho_B for the elements from the X_1 point to the X_2 point (by the ORDER, also
         for a zero-length element), rho_A = 1 elsewhere. Unknowns: the point values w; the advanced variable q = K w.
Element  (a < b, length L, density rho, point speeds v (nodes 0, interface points U), c = U - v):
         K_e = rho L [[1/3, 1/6], [1/6, 1/3]];  (R_e w)_a = -rho (w_b - w_a)(c_a/3 + c_b/6),
         (R_e w)_b = -rho (w_b - w_a)(c_a/6 + c_b/3);  Kdot_e = rho (v_b - v_a) [[1/3, 1/6], [1/6, 1/3]].
Time     q' = (Kdot + R) K^-1 q, classical RK4; K, Kdot, R at each stage time from the exact interface positions.
         The steps are cut at the node-crossing times (and at the measure times): within a sub-interval the order of
         the points is fixed. At a crossing (interface k on node j_k + 1) the two points swap their places in the
         order and their values (w and q): the values in position order are unchanged; no correction, no projection.
         (The arrays are in position-order slots: the values are re-keyed by point across a crossing; see do_crossing.)
         dt = min(c1 h / U, c2 / sigma_hat(t)), sigma_hat = 3 max_i sum_j |(Kdot + R)_ij| / (K_l)_ii, K_l = the lumped
         (row-sum) mass; the step is clipped to reach the sub-interval's end exactly.
Variants (E's tool rows): "body"; "K1" no interface points, uniform density; "K4" no swap at crossings (positions
         still advance); "K4b1" swap w only (the state q not swapped); "K4b2" swap q only (w from K^-1 q);
         "K4b3" swap at X_1 only; "phase32" the old phase definition X_1(0) = 0.25 + phi / 32, W = 0.35 + sqrt(2)/1000.
         E 7734526484: K4b2 is DROPPED as a tool row (equivalent to the spec: q is the state, w = K^-1 q, and at the
         crossing K_after = P K_before P^T); its replacements: "K4b2p" q swapped by point but the assembly order NOT
         moved (q and K index different points); "K4b2pp" q and order moved but the point speeds v NOT reassigned
         (after the crossing the node carries U and the interface point 0); "K4c" (a record) the steps NOT cut at the
         crossing times (the reorder happens at the end of the step that passes the node).
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_banded

U = 1.0
A13, A16 = 1.0 / 3.0, 1.0 / 6.0


def u0(x, const=False):
    if const:
        return np.ones_like(x)
    pi = PI_LD if x.dtype == np.longdouble else np.pi
    return 1 + np.sin(2 * pi * x) / 2 + np.cos(4 * pi * x) / 4


PI_LD = np.longdouble("3.14159265358979323846264338327950288")


def geometry(N, phi, psi, variant="body", dtype=np.float64):
    one = dtype(1)
    h = one / N
    if variant == "phase32":
        X1 = dtype("0.25") + dtype(phi) / 32
        W = dtype("0.35") + np.sqrt(dtype(2)) / 1000
    else:
        X1 = dtype("0.25") + dtype(phi) * h
        m = int(round(0.35 * N - psi))
        W = (m + dtype(psi)) * h
    return X1, W


class Model:
    def __init__(self, N, r, phi, psi, variant="body", const=False, c1=0.05, c2=1.0, dtype=np.float64):
        self.dt_ = dtype
        self.c13, self.c16 = dtype(1) / 3, dtype(1) / 6
        self.N, self.r, self.h = N, dtype(r), dtype(1) / N
        self.variant, self.const, self.c1, self.c2 = variant, const, dtype(c1), dtype(c2)
        self.iface = variant != "K1"
        if self.iface:
            X1, W = geometry(N, phi, psi, variant, dtype)
            self.X0 = np.array([X1, X1 + W], dtype=dtype)   # unwrapped starting positions
            self.j = [int(math.floor(x / self.h)) for x in self.X0]   # the node index left of each interface (unwrapped)
        self.t = dtype(0)
        self.v_over = {}                                             # K4b2pp: label -> speed (not reassigned)
        self._vnode = {}
        x = self.positions(0.0)
        self.q = None
        w0 = u0(np.mod(x, 1.0), const)
        K = self.assemble(0.0)[0]
        self.q = self.matvec(K, w0)
        self.qn = None

    # ---- the order of the points and their positions -------------------------------------------------------------
    def order(self):
        """list of point labels in position order: ('n', j) or ('i', k); interfaces after their left node."""
        N = self.N
        if not self.iface:
            return [("n", j) for j in range(N)]
        ins = {}
        for k in (0, 1):
            ins.setdefault(self.j[k] % N, []).append(k)
        out = []
        for j in range(N):
            out.append(("n", j))
            ks = ins.get(j, [])
            ks = sorted(ks, key=lambda k: self.X0[k] - self.j[k] * self.h)   # same cell: by offset at t=0 ordering
            for k in ks:
                out.append(("i", k))
        return out

    def offsets(self, t):
        """s_k(t) = X_k(t) - j_k h, clamped to [0, h] (rounding at the sub-interval ends)."""
        return [min(max(self.X0[k] + U * t - self.j[k] * self.h, 0.0), self.h) for k in (0, 1)]

    def positions(self, t, labels=None):
        labels = labels or self.order()
        h = self.h
        if self.iface:
            s = self.offsets(t)
        x = np.empty(len(labels), dtype=self.dt_)
        for p, (kind, idx) in enumerate(labels):
            x[p] = idx * h if kind == "n" else (self.j[idx] % self.N) * h + s[idx]
        return x

    # ---- assembly -------------------------------------------------------------------------------------------------
    def assemble(self, t):
        labels = self.order()
        M = len(labels)
        x = self.positions(t, labels)
        dt_ = self.dt_
        L = np.diff(np.concatenate([x, [x[0] + 1]]))                # element e between points e and e+1 (periodic)
        L = np.clip(L, 0, None)
        v = np.array([self.v_over.get((k, i), 0.0 if k == "n" else U) for k, i in labels], dtype=dt_)
        rho = np.ones(M, dtype=dt_)
        if self.iface:
            p1 = labels.index(("i", 0)); p2 = labels.index(("i", 1))
            e = p1
            while e != p2:                                           # elements from the X_1 point to the X_2 point
                rho[e] = self.r
                e = (e + 1) % M
        a = np.arange(M); b = (a + 1) % M
        c = U - v
        # K: diagonal d, super s (K[a, b] = K[b, a] = s_a), periodic
        A13, A16 = self.c13, self.c16
        d = np.zeros(M, dtype=dt_); s = rho * L * A16
        np.add.at(d, a, rho * L * A13); np.add.at(d, b, rho * L * A13)
        # Kdot
        kd_d = np.zeros(M, dtype=dt_); kd_s = rho * (v[b] - v[a]) * A16
        np.add.at(kd_d, a, rho * (v[b] - v[a]) * A13); np.add.at(kd_d, b, rho * (v[b] - v[a]) * A13)
        # R: rows a and b of each element act on (w_b - w_a)
        ga = -rho * (c[a] * A13 + c[b] * A16)                       # (R_e w)_a = ga (w_b - w_a)
        gb = -rho * (c[a] * A16 + c[b] * A13)                       # (R_e w)_b = gb (w_b - w_a)
        return (d, s), (kd_d, kd_s), (ga, gb), labels, x, rho, L

    @staticmethod
    def matvec(K, w):
        d, s = K
        return d * w + s * np.roll(w, -1) + np.roll(s * w, 1)

    @classmethod
    def solve(cls, K, q):
        """periodic tridiagonal solve. float64: Sherman-Morrison on the corner with a banded solve. longdouble (E
        7735011720: the K-3 diagnosis): the float64 solve, then 3 steps of iterative refinement with the residual in
        longdouble (the solve of K w = q to the longdouble precision while cond(K) eps_64 < 1)."""
        if q.dtype == np.float64:
            return cls._solve64(K, q)
        Kd = (K[0].astype(np.float64), K[1].astype(np.float64))
        w = cls._solve64(Kd, q.astype(np.float64)).astype(q.dtype)
        for _ in range(3):
            res = q - cls.matvec(K, w)
            w = w + cls._solve64(Kd, res.astype(np.float64)).astype(q.dtype)
        return w

    @staticmethod
    def _solve64(K, q):
        d, s = K
        M = len(d)
        gamma = -d[0]
        dd = d.copy(); dd[0] -= gamma; dd[-1] -= s[-1] * s[-1] / gamma
        ab = np.zeros((3, M)); ab[0, 1:] = s[:-1]; ab[1] = dd; ab[2, :-1] = s[:-1]
        uvec = np.zeros(M); uvec[0] = gamma; uvec[-1] = s[-1]
        y = solve_banded((1, 1), ab, q); z = solve_banded((1, 1), ab, uvec)
        vfac = (y[0] + s[-1] * y[-1] / gamma) / (1.0 + z[0] + s[-1] * z[-1] / gamma)
        return y - vfac * z

    @staticmethod
    def apply_R(G, w):
        ga, gb = G
        dw = np.roll(w, -1) - w                                       # w_b - w_a for element e = (e, e+1)
        out = ga * dw
        out = out + np.roll(gb * dw, 1)
        return out

    def rhs(self, t, q):
        K, KD, G, *_ = self.assemble(t)
        w = self.solve(K, q)
        return self.matvec(KD, w) + self.apply_R(G, w)

    def dense_ops(self, t):
        """dense K, Kdot + R, K_l at time t (for the operator sizes)."""
        K, KD, G, labels, x, rho, L = self.assemble(t)
        M = len(K[0])
        I = np.eye(M)
        Kd = np.column_stack([self.matvec(K, I[:, i]) for i in range(M)])
        A = np.column_stack([self.matvec(KD, I[:, i]) + self.apply_R(G, I[:, i]) for i in range(M)])
        R = np.column_stack([self.apply_R(G, I[:, i]) for i in range(M)])
        Kl = Kd.sum(axis=1)
        return Kd, A, R, Kl, labels, x, rho, L

    def sigma_hat(self, t):
        K, KD, G, labels, x, rho, L = self.assemble(t)
        M = len(K[0])
        d, s = K
        Kl = d + s + np.roll(s, 1)
        kd_d, kd_s = KD
        ga, gb = G
        # row sums of |Kdot + R|; element (a, b): row a gets -ga at a, +ga at b; row b gets -gb at a, +gb at b
        dg = kd_d.copy(); up = kd_s.copy(); lo = np.roll(kd_s, 1).copy()   # up: (i, i+1) ; lo: (i, i-1)
        dg += -ga; up += ga                                          # row a
        dg += np.roll(gb, 1); lo += -np.roll(gb, 1)                  # row b = a+1: -gb at a (= i-1), +gb at b (= i)
        rowsum = np.abs(dg) + np.abs(up) + np.abs(lo)
        return 3.0 * np.max(rowsum / Kl)

    # ---- crossings --------------------------------------------------------------------------------------------------
    def crossing_times(self, t_end):
        out = []
        if not self.iface:
            return out
        h = self.h
        for k in (0, 1):
            m = math.floor(self.X0[k] / h) + 1
            while True:
                tc = m * h - self.X0[k]
                if tc > t_end + 1e-15:
                    break
                if tc > 1e-15:
                    out.append((tc, k))
                m += 1
        return sorted(out)

    def do_crossing(self, k):
        """interface k reaches node j_k + 1. The values are re-keyed by POINT (label) across the crossing, then laid out
        in the new position order (an interface passing x = 1 moves from the last slot to the second: a rotation of
        the slots, not an exchange of two neighbours). The spec: the node's value <-> the interface point's value
        (both w and q; q is the state), and the two points exchange their places in the order.
        Variants (E 7734526484): K4 / K4b1 / K4b3 (at X_2): no exchange of the values by point (each point keeps its
        own q); K4b2p: the values exchanged by point but the order NOT moved (q and K index different points);
        K4b2pp: exchanged and moved, but the point speeds v not reassigned (the node keeps U, the interface 0)."""
        labels_old = self.order()
        qlab = dict(zip(labels_old, self.q))
        jn = (self.j[k] + 1) % self.N
        v = self.variant
        keep_own = v in ("K4", "K4b1") or (v == "K4b3" and k == 1)
        if not keep_own:
            qlab[("n", jn)], qlab[("i", k)] = qlab[("i", k)], qlab[("n", jn)]
        if v == "K4b2p":
            self.q = np.array([qlab[l] for l in labels_old])      # order not moved
            return
        if v == "K4b2pp":
            prev = self._vnode.get(k)
            if prev is not None:
                self.v_over.pop(prev, None)                       # only the latest crossing's assignment is kept wrong
            self.v_over[("n", jn)] = U
            self.v_over[("i", k)] = 0.0
            self._vnode[k] = ("n", jn)
        self.j[k] += 1                                              # the interface now right of node jn
        self.q = np.array([qlab[l] for l in self.order()])

    def do_crossing_plain(self, k):
        """the spec's exchange (re-keyed by point, then laid out in the new order): K4c at the end of a step."""
        labels_old = self.order()
        qlab = dict(zip(labels_old, self.q))
        jn = (self.j[k] + 1) % self.N
        qlab[("n", jn)], qlab[("i", k)] = qlab[("i", k)], qlab[("n", jn)]
        self.j[k] += 1
        self.q = np.array([qlab[l] for l in self.order()])

    # ---- the run ----------------------------------------------------------------------------------------------------
    def run(self, t_end, measure, on_measure=None, on_cross=None, on_step=None):
        cut = self.variant != "K4c"
        events = [(t, "m", None) for t in measure] + ([(t, "c", k) for t, k in self.crossing_times(t_end)] if cut else [])
        events = [(self.dt_(te), kd, kk) for te, kd, kk in events]
        events.sort(key=lambda e: (e[0], 0 if e[1] == "c" else 1))
        stats = {"steps": 0, "min_dt": float("inf"), "fine_time": 0.0}
        self.dts, self.msteps = [], []                               # for prototypes.time_alignment (the gate of #647)
        measure = [self.dt_(x) if not isinstance(x, self.dt_) else x for x in measure]
        t_end = self.dt_(t_end)
        h = self.h
        t = self.t
        for te, kind, k in events:
            while te - t > 1e-15:
                dt = min(self.c1 * h / U, self.c2 / self.sigma_hat(t))
                if dt < 0.5 * 0.05 * h / U:
                    stats["fine_time"] += float(min(dt, te - t))
                dt = min(dt, te - t)
                f = self.rhs
                q = self.q
                k1 = f(t, q); k2 = f(t + dt / 2, q + dt / 2 * k1); k3 = f(t + dt / 2, q + dt / 2 * k2); k4 = f(t + dt, q + dt * k3)
                self.q = q + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                t += dt
                self.dts.append(float(dt))
                stats["steps"] += 1
                if not cut and self.iface:                          # K4c: reorder at the end of the step that passed a node
                    for kk in (0, 1):
                        while self.X0[kk] + U * t - self.j[kk] * h > h + 1e-15:
                            self.do_crossing_plain(kk)
                stats["min_dt"] = min(stats["min_dt"], float(dt))
                if on_step:
                    on_step(self, t, dt)
            t = te
            self.t = t
            if kind == "c":
                before = self.snapshot(t) if on_cross else None
                self.do_crossing(k)
                if on_cross:
                    on_cross(self, t, k, before, self.snapshot(t))
            else:
                self.msteps.append(stats["steps"])
                if on_measure:
                    on_measure(self, t)
        stats["min_dt_h"] = stats["min_dt"] / float(h)
        stats["fine_fraction"] = stats["fine_time"] / float(t_end)
        return stats

    # ---- measures ---------------------------------------------------------------------------------------------------
    def snapshot(self, t):
        K, KD, G, labels, x, rho, L = self.assemble(t)
        w = self.solve(K, self.q)
        xe = np.mod(x, 1.0)
        ue = u0(np.mod(x - U * t, 1.0), self.const)
        e = w - ue
        one = np.ones(len(w), dtype=self.dt_)
        mass = float(one @ self.matvec(K, one))
        mom = float(one @ self.q)
        en = float(0.5 * self.q @ w)
        return {"t": t, "w": w, "x": xe, "labels": labels, "e": e, "mass": mass, "momentum": mom, "energy": en,
                "rho": rho, "L": L, "K": K}

    def regions(self, snap):
        """boolean masks of the points: near (M2: the cut cells and the delta = 1/16 neighbourhood), near4 (4 cells),
        far (farther than N/8 cells from both interfaces), all."""
        x = snap["x"]
        M = len(x)
        if not self.iface:
            return {"all": np.ones(M, bool)}
        t = snap["t"]
        X = np.mod(self.X0 + U * t, 1.0)
        dist = np.min([np.abs((x - Xk + 0.5) % 1.0 - 0.5) for Xk in X], axis=0)
        h = self.h
        cut = np.zeros(M, bool)
        for Xk in X:
            jl = math.floor(Xk / h)
            for j in (jl, jl + 1):
                cut |= np.abs(((x - j * h) + 0.5) % 1.0 - 0.5) < 1e-12
        cut |= dist < 1e-12
        return {"near_M2": cut | (dist <= 1.0 / 16), "near4": dist <= 4 * h, "far": dist > 1.0 / 8, "all": np.ones(M, bool)}

    def norms(self, snap):
        e = snap["e"]
        L = snap["L"]
        wgt1 = 0.5 * (L + np.roll(L, 1))                               # the lumped mass with density 1 (point weight)
        d, s = snap["K"]
        Kl = d + s + np.roll(s, 1)
        out = {}
        for name, msk in self.regions(snap).items():
            if not msk.any():
                continue
            ee = e[msk]; ww = wgt1[msk]
            out[name] = {"Linf": float(np.abs(ee).max()),
                         "L2loc": float(math.sqrt((ww * ee * ee).sum() / ww.sum())) if ww.sum() > 0 else None}
        out["all"]["L2_Kl"] = float(math.sqrt((Kl * e * e).sum()))
        return out

    def theta_heavy(self, t):
        """the cut width (in h) of the heavy phase in the two cells cut by the interfaces: the band (rho_B) is right of
        X_1 and left of X_2."""
        s = self.offsets(t)
        return [(self.h - s[0]) / self.h, s[1] / self.h]
