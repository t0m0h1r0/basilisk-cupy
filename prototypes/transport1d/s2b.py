"""#640 stage 2b (B "流してよい" 7745317225; C's design 7737631669 / 7738025766, audit/c170/c2b1_p2_design.md; E's lines
7737488615 / 7738074850 / 7745373547). The COMPARISON model with the degree-2 reconstruction: C0 piecewise quadratic,
Galerkin, integral-type mass. NOT CCD (results are not CCD results). Written from C's text; the library is not used.

Unknowns  the N + 2 point values (nodes + 2 interface points, as stage 2) and the N + 2 element-midpoint values, laid
          out in position-order slots: [w_0, m_0, w_1, m_1, ...] (m_e: the element between points e and e+1, periodic).
Element   basis (xi = (x - a)/L): phi_a = (1-xi)(1-2xi), phi_m = 4xi(1-xi), phi_b = xi(2xi-1); K_e = rho L Mh,
          Mh = [[4,2,-1],[2,16,2],[-1,2,4]]/30; R_e = -rho (c_a A + c_b B), A_kj = int phi_k (1-xi) phi_j', B_kj =
          int phi_k xi phi_j' (c = U - v, v = 0 at nodes, U at interface points); Kdot_e = rho (v_b - v_a) Mh.
          d/dt(K w) = (Kdot + R) w; the state is q = K w (reduced: q_r = T^T K T w_r).
Constraint (Q2c) an element between a node and an interface point of length L < delta h, delta = h^2 (B 7745729687:
          a RELATION, asserted in the constructor; the constant delta = 0.01 is not built), has its midpoint constrained:
          m* = 7/4 w_a - 3/4 w_b (node left, interface right: the trailing element) or -3/4 w_a + 7/4 w_b (interface
          left, node right: the leading element); Galerkin in that subspace (T^T K T, T^T (Kdot + R) T). Switch times
          are events: ON at s_k = h - delta h (the leading element), the crossing at s_k = h (the zero-length element
          E0 turns from leading to trailing), OFF at s_k = delta h. ON is the K-orthogonal PROJECTION onto the new
          subspace (C 7745709867: u' = u - K^-1 c (c^T u)/(c^T K^-1 c); mass and momentum exact, dE <= 0); OFF keeps
          the function.
Crossing  the point values and the long elements' midpoints are carried by POSITION (slots; a crossing of x = 1
          rotates the slots), E0's midpoint follows its (new) constraint: the function changes only on E0 (measure 0).
          "A" (the leading element always constrained): the new leading element is constrained by the projection at the
          crossing.
Time      "C" (the model) and "A": RK4 with dt = min(c1 h/U, c2/sigma_hat), sigma_hat = (1/c_J) sqrt(||B||_inf ||B||_1),
          B = D^-1/2 (T^T (Kdot+R) T) D^-1/2, D = diag(T^T K T), c_J = 0.45 (C 7746835995), cut at every event. "U" (no constraint): 2-stage Gauss (implicit, order 4), dt = c1 h
          / U. longdouble: float64 LU + longdouble residual refinement.
Variants  (E's lines: tool rows that must break) "K4": the points keep their own values at a crossing (no exchange by
          position); "K4a": E0's constraint direction NOT swapped at the crossing (kept until OFF).
"""
from __future__ import annotations

import math
from fractions import Fraction as Fr

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from prototypes.transport1d import s2

U = 1.0
u0 = s2.u0
geometry = s2.geometry


# ---- exact reference integrals (polynomials in xi as Fraction coefficient lists) --------------------------------------
def _pmul(a, b):
    out = [Fr(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def _pint01(a):
    return sum(c / (k + 1) for k, c in enumerate(a))


def _pder(a):
    return [k * c for k, c in enumerate(a)][1:] or [Fr(0)]


_PHI = [[Fr(1), Fr(-3), Fr(2)], [Fr(0), Fr(4), Fr(-4)], [Fr(0), Fr(-1), Fr(2)]]     # phi_a, phi_m, phi_b
_MH = [[_pint01(_pmul(_PHI[k], _PHI[j])) for j in range(3)] for k in range(3)]
_A = [[_pint01(_pmul(_pmul(_PHI[k], [Fr(1), Fr(-1)]), _pder(_PHI[j]))) for j in range(3)] for k in range(3)]
_B = [[_pint01(_pmul(_pmul(_PHI[k], [Fr(0), Fr(1)]), _pder(_PHI[j]))) for j in range(3)] for k in range(3)]
ALPHA_TRAIL = (Fr(7, 4), Fr(-3, 4))      # node left, interface right
ALPHA_LEAD = (Fr(-3, 4), Fr(7, 4))       # interface left, node right


def u0pp(x, const=False):
    """the second derivative of stage 2's initial field u0 = 1 + sin(2 pi x)/2 + cos(4 pi x)/4 (analytic)."""
    if const:
        return np.zeros_like(x)
    pi = s2.PI_LD if x.dtype == np.longdouble else np.pi
    return -2 * pi ** 2 * np.sin(2 * pi * x) - 4 * pi ** 2 * np.cos(4 * pi * x)


def _mat(F, dt_):
    return np.array([[dt_(x.numerator) / dt_(x.denominator) for x in row] for row in F], dtype=dt_)


class Model(s2.Model):
    """inherits the point order, the positions and the crossing times from stage 2's model (s2.Model): the same
    points and the same interface placement; the unknowns, the matrices and the stepping are its own."""

    def __init__(self, N, r, phi, psi, variant="C", const=False, c1=0.05, c2=1.0, dtype=np.float64, delta=None, init="corrected", delta_pow=2):
        self.scheme = variant if variant in ("C", "A", "U") else "C"
        self.mut = variant if variant in ("K4", "K4a") else None
        ring = variant == "K1"                                # E's S1: the ring without interface points
        super().__init__(N, r, phi, psi, variant="K1" if ring else "body", const=const, c1=c1, c2=c2, dtype=dtype)
        # B 7745729687 / 7745789048: delta = h^2 as a RELATION (fixed before any run); the constant delta = 0.01 is not built.
        # B 7763720616: delta = h^3 (the one allowed construction fix; the h^2 records are kept apart)
        if delta_pow not in (2, 3):
            raise ValueError("delta_pow must be 2 or 3")
        self.delta_pow = delta_pow
        want = self.h ** delta_pow
        self.delta = want if delta is None else dtype(delta)
        if not abs(self.delta - want) <= 1e-12 * want:
            raise ValueError("delta must be h^%d (B 7745729687 / 7763720616): got %r for h = %r" % (delta_pow, self.delta, self.h))
        self.variant = variant
        dt_ = dtype
        self.Mh, self.Ah, self.Bh = _mat(_MH, dt_), _mat(_A, dt_), _mat(_B, dt_)
        self.coef = {"trail": tuple(dt_(x.numerator) / dt_(x.denominator) for x in ALPHA_TRAIL),
                     "lead": tuple(dt_(x.numerator) / dt_(x.denominator) for x in ALPHA_LEAD)}
        self.e0_kept = {}                                   # K4a: interface k -> the kept (lead) coefficients
        self.switches = []
        ux = np.linspace(0, 1, 20001)
        uu = s2.u0(ux) if not const else np.ones_like(ux)
        du = np.gradient(uu, ux)
        self.max_uup, self.max_u = float(np.abs(uu * du).max()), float(np.abs(uu).max())
        # the initial full state: point values and midpoint values = u0 at their positions; constrained mids = m*
        lab = self.order()
        x = self.positions(dt_(0), lab)
        M = len(lab)
        L = self._lengths(x)
        xm = np.mod(x + L / 2, 1)
        wf = np.empty(2 * M, dtype=dt_)
        wf[0::2] = s2.u0(np.mod(x, 1), const)
        wf[1::2] = s2.u0(xm, const)
        # C 7745966760 / E 7746011230: the initial midpoint m = u(x_mid) + L^2 u''(x_mid) / 48 (the spurious branch not
        # excited at O(h^2)); "standard" (the plain interpolation) is the tool row K-7b
        self.init = init
        if init == "corrected":
            wf[1::2] += L * L * u0pp(xm, const) / 48
        elif init != "standard":
            raise ValueError(init)
        self._set_constraints(dt_(0), lab)
        self.wf = self._apply_constraints(wf)
        self.q = self._q_from_full(dt_(0), self.wf)

    # ---- geometry helpers ----------------------------------------------------------------------------------------
    def _lengths(self, x):
        L = np.diff(np.concatenate([x, [x[0] + 1]]))
        return np.clip(L, 0, None)

    @property
    def ndof(self):
        return 2 * len(self.order())

    def _set_constraints(self, t, lab=None):
        self._lead_on, self._trail_on = {}, {}
        if not self.iface:
            self._cons_lab = self.order(); self._cons = [None] * len(self._cons_lab)
            return
        s = self.offsets(t)
        for k in (0, 1):
            # L = delta h exactly counts as constrained (the ON switch is at L = delta h; an ON at t = 0 is not an event)
            self._lead_on[k] = self.scheme != "U" and (self.scheme == "A" or (self.h - s[k]) <= self.delta * self.h * (1 + 1e-12))
            self._trail_on[k] = self.scheme != "U" and s[k] < self.delta * self.h
        self._cons_lab, self._cons = self._status_fixed()

    def _status_fixed(self):
        lab = self.order()
        M = len(lab)
        cons = [None] * M
        if not self.iface:
            return lab, cons
        for k in (0, 1):
            pi = lab.index(("i", k))
            if self._lead_on[k]:
                cons[pi] = ("lead",) + self.coef["lead"]
            if self._trail_on[k]:
                kc = self.e0_kept.get(k)
                cons[(pi - 1) % M] = ("trail",) + (kc if kc is not None else self.coef["trail"])
        return lab, cons

    def _lmap(self):
        """the per-element local reduction (cached while the order and the constraints do not change):
        P (M, 3, 3) with local = P @ (r_a, r_m, r_b) (a constrained midpoint row is (alpha, 0, beta) and its r_m column
        is zero), ridx (M, 3) the reduced indices (-1 for a constrained midpoint), n_red. The reduced ordering is the
        same as _T's (the free full indices in order)."""
        key = (tuple(self.j) if self.iface else (), tuple(None if c is None else (c[0], float(c[1]), float(c[2])) for c in self._cons))
        if getattr(self, "_lmap_key", None) == key:
            return self._lmap_val
        M = len(self._cons)
        n = 2 * M
        free = self._free()
        pos = np.full(n, -1)
        pos[free] = np.arange(len(free))
        a = np.arange(M)
        ridx = np.stack([pos[2 * a], pos[2 * a + 1], pos[(2 * a + 2) % n]], axis=1)
        P = np.zeros((M, 3, 3), dtype=self.dt_)
        P[:, 0, 0] = 1; P[:, 2, 2] = 1; P[:, 1, 1] = 1
        for e, c in enumerate(self._cons):
            if c is not None:
                P[e, 1, 1] = 0; P[e, 1, 0] = c[1]; P[e, 1, 2] = c[2]
        self._lmap_key, self._lmap_val = key, (P, ridx, len(free))
        return self._lmap_val

    def _red_local(self, Ml, P):
        return np.einsum("eki,ekl,elj->eij", P, Ml, P)

    def _red_sparse(self, Rl_loc, ridx, nr):
        rows = np.repeat(ridx, 3, axis=1).ravel(); cols = np.tile(ridx, (1, 3)).ravel(); vals = np.asarray(Rl_loc, dtype=np.float64).ravel()
        ok = (rows >= 0) & (cols >= 0)
        return sp.csc_matrix((vals[ok], (rows[ok], cols[ok])), shape=(nr, nr))

    def _red_matvec(self, Rl_loc, ridx, nr, x):
        xl = np.where(ridx >= 0, x[np.maximum(ridx, 0)], 0)
        yl = np.einsum("eij,ej->ei", Rl_loc, xl)
        ok = ridx >= 0
        if x.dtype == np.float64:
            return np.bincount(ridx[ok], weights=yl[ok], minlength=nr)
        y = np.zeros(nr, dtype=x.dtype)
        np.add.at(y, ridx[ok], yl[ok])
        return y

    def _apply_constraints(self, wf):
        M = len(self._cons)
        wf = wf.copy()
        for e, c in enumerate(self._cons):
            if c is not None:
                wf[2 * e + 1] = c[1] * wf[2 * e] + c[2] * wf[(2 * e + 2) % (2 * M)]
        return wf

    def _free(self):
        M = len(self._cons)
        return [i for i in range(2 * M) if not (i % 2 == 1 and self._cons[i // 2] is not None)]

    # ---- element matrices ----------------------------------------------------------------------------------------
    def elements(self, t):
        lab = self._cons_lab
        x = self.positions(t, lab)
        L = self._lengths(x)
        M = len(lab)
        v = np.array([self.v_over.get(l, 0.0 if l[0] == "n" else U) for l in lab], dtype=self.dt_)
        rho = np.ones(M, dtype=self.dt_)
        if self.iface:
            p1, p2 = lab.index(("i", 0)), lab.index(("i", 1))
            e = p1
            while e != p2:
                rho[e] = self.r
                e = (e + 1) % M
        a = np.arange(M)
        b = (a + 1) % M
        ca, cb = U - v[a], U - v[b]
        Kl = (rho * L)[:, None, None] * self.Mh[None]
        KDl = (rho * (v[b] - v[a]))[:, None, None] * self.Mh[None]
        Rl = -(rho[:, None, None]) * (ca[:, None, None] * self.Ah[None] + cb[:, None, None] * self.Bh[None])
        idx = np.stack([2 * a, 2 * a + 1, (2 * a + 2) % (2 * M)], axis=1)
        return idx, Kl, KDl, Rl, x, L, rho, lab

    @staticmethod
    def lmatvec(idx, Ml, x):
        y = np.zeros(len(x), dtype=x.dtype)
        for k in range(3):
            for j in range(3):
                np.add.at(y, idx[:, k], Ml[:, k, j] * x[idx[:, j]])
        return y

    def _T(self, n_full):
        free = self._free()
        pos = {f: i for i, f in enumerate(free)}
        rows, cols, vals = [], [], []
        for f in free:
            rows.append(f); cols.append(pos[f]); vals.append(1.0)
        M = n_full // 2
        for e, c in enumerate(self._cons):
            if c is not None:
                rows += [2 * e + 1, 2 * e + 1]; cols += [pos[2 * e], pos[(2 * e + 2) % n_full]]
                vals += [float(c[1]), float(c[2])]
        return sp.csc_matrix((vals, (rows, cols)), shape=(n_full, len(free))), free, pos

    def _expand(self, wr, free):
        n = 2 * len(self._cons)
        wf = np.zeros(n, dtype=self.dt_)
        wf[free] = wr
        return self._apply_constraints(wf)

    def _reduce(self, y, free, pos):
        yr = y[free].copy()
        n = len(y)
        for e, c in enumerate(self._cons):
            if c is not None:
                yr[pos[2 * e]] += c[1] * y[2 * e + 1]
                yr[pos[(2 * e + 2) % n]] += c[2] * y[2 * e + 1]
        return yr

    @staticmethod
    def _sparse(idx, Ml, n):
        r = np.repeat(idx, 3, axis=1).ravel(); c = np.tile(idx, (1, 3)).ravel()
        return sp.csc_matrix((np.asarray(Ml, dtype=np.float64).ravel(), (r, c)), shape=(n, n))

    def _solve_r(self, t, qr):
        idx, Kl, KDl, Rl, x, L, rho, lab = self.elements(t)
        n = 2 * len(lab)
        T, free, pos = self._T(n)
        Kr64 = (T.T @ self._sparse(idx, Kl, n) @ T).tocsc()
        lu = splu(Kr64)
        wr = lu.solve(np.asarray(qr, dtype=np.float64)).astype(self.dt_)
        if self.dt_ is not np.float64:
            for _ in range(3):
                res = qr - self._reduce(self.lmatvec(idx, Kl, self._expand(wr, free)), free, pos)
                wr = wr + lu.solve(np.asarray(res, dtype=np.float64)).astype(self.dt_)
        return wr, (idx, Kl, KDl, Rl, x, L, rho, lab, T, free, pos)

    def rhs(self, t, qr):
        """the hot path: the reduced matrices assembled from the per-element local reductions (P^T M_e P)."""
        idx, Kl, KDl, Rl, x, L, rho, lab = self.elements(t)
        P, ridx, nr = self._lmap()
        Kr_l = self._red_local(Kl, P)
        Ar_l = self._red_local(KDl + Rl, P)
        lu = splu(self._red_sparse(Kr_l, ridx, nr))
        wr = lu.solve(np.asarray(qr, dtype=np.float64)).astype(self.dt_)
        if self.dt_ is not np.float64:
            for _ in range(3):
                res = qr - self._red_matvec(Kr_l, ridx, nr, wr)
                wr = wr + lu.solve(np.asarray(res, dtype=np.float64)).astype(self.dt_)
        return self._red_matvec(Ar_l, ridx, nr, wr)

    def _q_from_full(self, t, wf):
        idx, Kl, *_ = self.elements(t)
        n = len(wf)
        T, free, pos = self._T(n)
        return self._reduce(self.lmatvec(idx, Kl, wf), free, pos)

    def full_state(self, t):
        if self.scheme == "U":
            # U: at a crossing instant the zero-length element's midpoint has no mass (K singular): solve with that
            # midpoint eliminated for this instant only (its value is then the leading m*; q there is ~0)
            L = self._lengths(self.positions(t, self._cons_lab))
            zero = [e for e in range(len(L)) if L[e] < 1e-14 * float(self.h)]
            if zero:
                keep = self._cons
                self._cons = list(keep)
                for e in zero:
                    self._cons[e] = ("lead",) + self.coef["lead"]
                n = 2 * len(self._cons)
                T, free, pos = self._T(n)
                qr = self._reduce(self.q, free, pos)
                wr, (idx, Kl, KDl, Rl, x, L2, rho, lab, T, free, pos) = self._solve_r(t, qr)
                wf = self._expand(wr, free)
                self._cons = keep
                return wf, idx, Kl, x, L2, rho, lab
        wr, (idx, Kl, KDl, Rl, x, L, rho, lab, T, free, pos) = self._solve_r(t, self.q)
        return self._expand(wr, free), idx, Kl, x, L, rho, lab

    # C 7746835995 / 7746900930: K_red >= c_J diag(K_red): the projection set 0.45 (proof + plateau 0.4997..0.5000);
    # the "always constrained" set (record only) 0.18 (numerical lower bound 0.2045, no proof)
    C_J = 0.45
    C_J_A = 0.18

    def sigma_hat(self, t):
        """C 7746835995: sigma_hat = (1/c_J) sqrt(||B||_inf ||B||_1), B = D^-1/2 (Kdot+R)_red D^-1/2, D = diag(T^T K T)
        (always positive). An upper bound of the spectral radius of K_red^-1 (Kdot+R)_red when K_red >= c_J D. The
        row-sum lumping of stage 2 is not used: for P2 with the constraint it can be zero or negative (#640 7746731671)."""
        idx, Kl, KDl, Rl, x, L, rho, lab = self.elements(t)
        P, ridx, nr = self._lmap()
        Ar = self._red_sparse(self._red_local(KDl + Rl, P), ridx, nr).tocsr()
        Kr = self._red_sparse(self._red_local(Kl, P), ridx, nr).tocsr()
        dm = 1.0 / np.sqrt(Kr.diagonal())
        Bm = abs(sp.diags(dm) @ Ar @ sp.diags(dm))
        ninf = float(np.asarray(Bm.sum(axis=1)).max())
        n1 = float(np.asarray(Bm.sum(axis=0)).max())
        return self.dt_(math.sqrt(ninf * n1) / (self.C_J_A if self.scheme == "A" else self.C_J))

    def dense_ops(self, t):
        idx, Kl, KDl, Rl, x, L, rho, lab = self.elements(t)
        n = 2 * len(lab)
        T, free, pos = self._T(n)
        Kr = (T.T @ self._sparse(idx, Kl, n) @ T).toarray()
        Rr = (T.T @ self._sparse(idx, Rl, n) @ T).toarray()
        Ar = (T.T @ (self._sparse(idx, KDl, n) + self._sparse(idx, Rl, n)) @ T).toarray()
        return Kr, Ar, Rr, Kr.sum(axis=1), lab, x, rho, L

    # ---- events --------------------------------------------------------------------------------------------------
    def switch_times(self, t_end):
        out = []
        if self.scheme == "U" or not self.iface:
            return out
        h = self.h
        for k in (0, 1):
            m = math.floor(self.X0[k] / h)
            while True:
                base = m * h - self.X0[k]
                for frac, kind in ((self.delta, "off"), (1 - self.delta, "on")):
                    if kind == "on" and self.scheme == "A":
                        continue
                    tc = base + frac * h
                    if 1e-15 < tc <= t_end + 1e-15:
                        out.append((self.dt_(tc), kind, k))
                if base > t_end:
                    break
                m += 1
        return sorted(out, key=lambda e: float(e[0]))

    def _energy(self, t, wf):
        idx, Kl, *_ = self.elements(t)
        return wf @ self.lmatvec(idx, Kl, wf) / 2

    def _momentum(self, t, wf):
        idx, Kl, *_ = self.elements(t)
        return np.ones(len(wf), dtype=self.dt_) @ self.lmatvec(idx, Kl, wf)

    def _project(self, t, wf, new_status):
        """C 7745709867: the switch free -> constrained is the K-orthogonal projection onto the new subspace, taken in
        the CURRENT reduced space (the other constraints stay): u' = u - K^-1 c (c^T u) / (c^T K^-1 c) with c the new
        constraint functional m - (alpha w_a + beta w_b). Then the new status is set (the projected state satisfies it).
        Returns (wf', info) with c^T u, c^T K^-1 c and the energy change by the formula -1/2 (c^T u)^2 / (c^T K^-1 c)."""
        n = len(wf)
        old = list(self._cons)
        self._cons_lab, self._cons = new_status()
        new = [e for e in range(len(self._cons)) if self._cons[e] is not None and old[e] is None]
        changed = [e for e in range(len(self._cons)) if self._cons[e] is not None and old[e] is not None
                   and (self._cons[e][1], self._cons[e][2]) != (old[e][1], old[e][2])]
        assert not changed, "a constraint changed its coefficients at a switch"
        self._cons = old
        T, free, pos = self._T(n)
        idx, Kl, *_ = self.elements(t)
        P, ridx, nr = self._lmap()
        Kr_l = self._red_local(Kl, P)
        lu = splu(self._red_sparse(Kr_l, ridx, nr))
        wr = wf[free]
        info = []
        for e in new:
            c = np.zeros(n, dtype=self.dt_)
            _, al, be = self._cons_after[e]
            c[2 * e + 1] = 1; c[2 * e] -= al; c[(2 * e + 2) % n] -= be
            cr = self._reduce(c, free, pos)
            y = lu.solve(np.asarray(cr, dtype=np.float64)).astype(self.dt_)
            if self.dt_ is not np.float64:
                for _ in range(4):
                    y = y + lu.solve(np.asarray(cr - self._red_matvec(Kr_l, ridx, nr, y), dtype=np.float64)).astype(self.dt_)
            cu, cKc = cr @ wr, cr @ y
            wr = wr - y * (cu / cKc)
            info.append({"e": e, "cu": cu, "cKc": cKc, "dE_formula": -cu * cu / (2 * cKc)})
        wf2 = self._expand(wr, free)
        self._cons_lab, self._cons = new_status()
        resid = max((abs(float(wf2[2 * e + 1] - self._cons[e][1] * wf2[2 * e] - self._cons[e][2] * wf2[(2 * e + 2) % n]))
                     for e in new), default=0.0)
        return self._apply_constraints(wf2), info, resid

    def _status_after(self):
        """the fixed status computed from the current flags, also kept for _project (the new coefficients)."""
        lab, cons = self._status_fixed()
        self._cons_after = cons
        return lab, cons

    def _switch_record(self, t, kind, k, wf, wf2, info, resid):
        e_old, e_new = self._energy(t, wf), self._energy(t, wf2)
        p_old, p_new = self._momentum(t, wf), self._momentum(t, wf2)
        idx, Kl, KDl, Rl, x, L, rho, lab = self.elements(t)
        h3 = float(self.h) ** 3
        dpts = np.abs(np.asarray(wf2[0::2] - wf[0::2], dtype=float))
        rec = {"t": float(t), "kind": kind, "k": k, "E0": float(e_old), "P0": float(p_old),
               "dE": float(e_new - e_old), "dE_rel": float((e_new - e_old) / abs(e_old)),
               "dP": float(p_new - p_old), "dP_rel": float((p_new - p_old) / abs(p_old)),
               "push_max_over_h3": float(dpts.max() / h3), "constraint_resid": resid, "proj": []}
        for d in info:
            e = d["e"]
            rec["proj"].append({"e": e, "L_over_h": float(L[e] / self.h), "rho": float(rho[e]), "cu": float(d["cu"]),
                                "cKc": float(d["cKc"]), "dE_formula": float(d["dE_formula"]),
                                "dm": float(wf2[2 * e + 1] - wf[2 * e + 1])})
        self.switches.append(rec)

    def do_switch(self, t, kind, k):
        wf, *_ = self.full_state(t)
        if kind == "on":
            self._lead_on[k] = True
            wf2, info, resid = self._project(t, wf, self._status_after)
        else:                                                 # OFF: the function is kept (the midpoint becomes free)
            self._trail_on[k] = False
            self.e0_kept.pop(k, None)
            self._cons_lab, self._cons = self._status_fixed()
            wf2, info, resid = self._apply_constraints(wf), [], 0.0
        self._switch_record(t, kind, k, wf, wf2, info, resid)
        self.wf = wf2
        self.q = self._q_from_full(t, wf2)

    def do_crossing(self, k):
        """interface k reaches node j_k + 1 (E0 has length 0): carry by position (rotation across x = 1)."""
        t = self.t
        wf, *_ = self.full_state(t)
        lab_old = list(self._cons_lab)
        M = len(lab_old)
        jn = (self.j[k] + 1) % self.N
        pts, mids = wf[0::2].copy(), wf[1::2].copy()
        sw = list(lab_old)
        a, b = sw.index(("i", k)), sw.index(("n", jn))
        sw[a], sw[b] = sw[b], sw[a]
        self.j[k] += 1
        lab_new = self.order()
        r = next(rr for rr in range(M) if all(lab_new[i] == sw[(i + rr) % M] for i in range(M)))
        new_pts = np.array([pts[(i + r) % M] for i in range(M)], dtype=self.dt_)
        new_mid = np.array([mids[(i + r) % M] for i in range(M)], dtype=self.dt_)
        if self.mut == "K4":                                   # the points keep their own values (by label)
            new_pts = np.array([pts[lab_old.index(l)] for l in lab_new], dtype=self.dt_)
        # E0: lead -> trail (both constrained: L = 0 < delta h)
        if self.scheme != "U":
            self._lead_on[k] = False
            self._trail_on[k] = True
            if self.mut == "K4a":
                self.e0_kept[k] = self.coef["lead"]
        self._cons_lab, self._cons = self._status_fixed()
        wf2 = np.empty(2 * M, dtype=self.dt_)
        wf2[0::2], wf2[1::2] = new_pts, new_mid
        if self.scheme == "A":                                 # the new leading element: constrained by the projection
            wf2 = self._apply_constraints(wf2)                 # (E0's midpoint: length 0, no mass)
            self.wf = wf2
            self.q = self._q_from_full(t, wf2)
            wfa = wf2
            self._lead_on[k] = True
            wf2, info, resid = self._project(t, wfa, self._status_after)
            self._switch_record(t, "on_at_cross", k, wfa, wf2, info, resid)
        if self.scheme == "U":                                 # E0 has no mass: give it the trailing m* (any value works)
            pe = (self._cons_lab.index(("i", k)) - 1) % M
            c = self.coef["trail"]
            wf2[2 * pe + 1] = c[0] * wf2[2 * pe] + c[1] * wf2[(2 * pe + 2) % (2 * M)]
        wf2 = self._apply_constraints(wf2)
        self.wf = wf2
        self.q = self._q_from_full(t, wf2)

    # ---- the run (the same events and the same step rule as stage 2, plus the switches) ---------------------------
    def run(self, t_end, measure, on_measure=None, on_cross=None, on_step=None):
        dt_ = self.dt_
        h = self.h
        measure = [dt_(x) for x in measure]
        t_end = dt_(t_end)
        events = [(t, "m", None) for t in measure] + [(dt_(t), "c", k) for t, k in self.crossing_times(t_end)]
        events += [(t, "s_" + kind, k) for t, kind, k in self.switch_times(t_end)]
        events.sort(key=lambda e: (float(e[0]), {"c": 0, "s_on": 1, "s_off": 1, "m": 2}[e[1]]))
        stats = {"steps": 0, "min_dt": float("inf"), "fine_time": 0.0}
        self.dts, self.msteps = [], []
        t = self.t
        for te, kind, k in events:
            while te - t > 1e-15:
                if self.scheme == "U":
                    dt = min(self.c1 * h / U, te - t)
                    self.q = self._gauss2(t, dt)
                else:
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
                stats["min_dt"] = min(stats["min_dt"], float(dt))
            t = te
            self.t = t
            if kind == "c":
                before = self.snapshot(t) if on_cross else None
                self.do_crossing(k)
                if on_cross:
                    on_cross(self, t, k, before, self.snapshot(t))
            elif kind in ("s_on", "s_off"):
                self.do_switch(t, kind[2:], k)
            else:
                self.msteps.append(stats["steps"])
                if on_measure:
                    on_measure(self, t)
        stats["min_dt_h"] = stats["min_dt"] / float(h)
        stats["fine_fraction"] = stats["fine_time"] / float(t_end)
        return stats

    def _gauss2(self, t, dt):
        """2-stage Gauss on K(t) w' = R(t) w written for q: K(t_i) W_i - dt sum_j a_ij (Kdot+R)(t_j) W_j = q_n."""
        s3 = math.sqrt(3.0)
        c = (0.5 - s3 / 6, 0.5 + s3 / 6)
        A = ((0.25, 0.25 - s3 / 6), (0.25 + s3 / 6, 0.25))
        mats, loc = [], []
        for ci in c:
            idx, Kl, KDl, Rl, x, L, rho, lab = self.elements(t + self.dt_(ci) * dt if self.dt_ is np.float64 else
                                                             t + (self.dt_(0.5) + (-1 if ci < 0.5 else 1) * self.dt_(3) ** self.dt_(0.5) / 6) * dt)
            n = 2 * len(lab)
            loc.append((idx, Kl, KDl, Rl))
            mats.append((self._sparse(idx, Kl, n), self._sparse(idx, KDl, n) + self._sparse(idx, Rl, n)))
        n = mats[0][0].shape[0]
        blocks = [[mats[i][0] * (1.0 if i == j else 0.0) - dt * A[i][j] * mats[j][1] for j in range(2)] for i in range(2)]
        big = sp.bmat(blocks, format="csc").astype(np.float64)
        lu = splu(big)
        W = lu.solve(np.concatenate([self.q, self.q]).astype(np.float64)).astype(self.dt_)
        if self.dt_ is np.float64:
            F = [mats[j][1] @ W[j * n:(j + 1) * n] for j in range(2)]
            return self.q + dt * 0.5 * (F[0] + F[1])
        # longdouble: iterative refinement with the residual in longdouble (element matrices, not the float64 sparse)
        dt = self.dt_(dt)
        ops = [(idx, Kl, KDl + Rl) for (idx, Kl, KDl, Rl) in loc]
        s3 = self.dt_(3) ** self.dt_(0.5)
        AL = ((self.dt_(0.25), self.dt_(0.25) - s3 / 6), (self.dt_(0.25) + s3 / 6, self.dt_(0.25)))
        for _ in range(4):
            Wj = [W[:n], W[n:]]
            AW = [self.lmatvec(ops[j][0], ops[j][2], Wj[j]) for j in range(2)]
            res = np.concatenate([self.q - (self.lmatvec(ops[i][0], ops[i][1], Wj[i]) - dt * (AL[i][0] * AW[0] + AL[i][1] * AW[1]))
                                  for i in range(2)])
            W = W + lu.solve(np.asarray(res, dtype=np.float64)).astype(self.dt_)
        AW = [self.lmatvec(ops[j][0], ops[j][2], W[j * n:(j + 1) * n]) for j in range(2)]
        return self.q + dt / 2 * (AW[0] + AW[1])

    # ---- measures (the points: the same places as stage 2; the midpoints apart) -----------------------------------
    def snapshot(self, t):
        wf, idx, Kl, x, L, rho, lab = self.full_state(t)
        self.wf = wf
        xe = np.mod(x, 1)
        pts, mids = wf[0::2], wf[1::2]
        e = pts - s2.u0(np.mod(x - U * t, 1), self.const)
        xm = np.mod(x + L / 2, 1)
        e_mid = mids - s2.u0(np.mod(xm - U * t, 1), self.const)
        one = np.ones(len(wf), dtype=self.dt_)
        Kw = self.lmatvec(idx, Kl, wf)
        raw = {"mass": one @ self.lmatvec(idx, Kl, one), "momentum": one @ Kw, "energy": wf @ Kw / 2}
        d = np.zeros(len(L), dtype=self.dt_)
        d += L / 2; d += np.roll(L, 1) / 2                            # point weights (density 1) for the local L2
        return {"t": t, "w": pts, "x": xe, "labels": lab, "e": e, "e_extra": e_mid, "L": L, "rho": rho, "wf": wf,
                "mass": float(raw["mass"]), "momentum": float(raw["momentum"]), "energy": float(raw["energy"]), "raw": raw,
                "K": (d, np.zeros_like(d))}

    def interfaces(self, t):
        return np.mod(self.X0 + U * t, 1) if self.iface else np.array([])

    def fn_jump(self, b, a):
        """the reconstructed function before / after a crossing, compared on 16 points inside every element of
        positive length of both orders (E0 has length 0: excluded) -- C 7738231558: apart from the coincident points'
        value difference (cross_record)."""
        def evalf(snap, xq):
            x = np.asarray(snap["x"], float); L = np.asarray(snap["L"], float); wf = np.asarray(snap["wf"], float)
            M = len(x)
            out = np.full(len(xq), np.nan)
            for e in range(M):
                if L[e] <= 0:
                    continue
                xi = ((xq - x[e]) % 1.0) / L[e]
                inside = (xi > 1e-9) & (xi < 1 - 1e-9)
                wa, wm, wb = wf[2 * e], wf[2 * e + 1], wf[(2 * e + 2) % (2 * M)]
                z = xi[inside]
                out[inside] = wa * (1 - z) * (1 - 2 * z) + wm * 4 * z * (1 - z) + wb * z * (2 * z - 1)
            return out
        pts = []
        for snap in (b, a):
            x = np.asarray(snap["x"], float); L = np.asarray(snap["L"], float)
            for e in range(len(x)):
                if L[e] > 0:
                    pts.append(np.mod(x[e] + L[e] * (np.arange(16) + 0.5) / 16, 1.0))
        xq = np.concatenate(pts)
        fb, fa = evalf(b, xq), evalf(a, xq)
        ok = ~np.isnan(fb) & ~np.isnan(fa)
        return float(np.abs(fb[ok] - fa[ok]).max())

    def cross_record(self, b, a):
        """the coincident points' value difference |w_X - w_node| at the crossing (C 7738231558: a different
        quantity from the function's continuity)."""
        x = np.asarray(b["x"], float); w = np.asarray(b["w"], float)
        d = 0.0
        for i in range(len(x)):
            j = (i + 1) % len(x)
            if abs(((x[j] - x[i]) + 0.5) % 1.0 - 0.5) < 1e-12:
                d = max(d, abs(w[j] - w[i]))
        return {"coincident_diff": d}

    def run_extra(self):
        """the switch records (B 7745789048 item: per switch the energy decrease, the momentum change, the push of the
        point values / h^3, the constraint residual c^T P u) and the delta relation."""
        sw = self.switches
        on = [s for s in sw if s["kind"].startswith("on")]
        return {"delta": float(self.delta), "delta_pow": self.delta_pow,
                "delta_over_hpow": float(self.delta / self.h ** self.delta_pow), "switches": len(sw),
                "switch_on": len(on),
                "dP_rel_abs_max": max((abs(s["dP_rel"]) for s in sw), default=0.0),
                "dE_rel_max": max((s["dE_rel"] for s in sw), default=0.0),
                "dE_sum": sum(s["dE"] for s in sw),
                "dE_over_formula": [s["dE"] / s["proj"][0]["dE_formula"] if s["proj"] and s["proj"][0]["dE_formula"] else None for s in on],
                "push_over_h3_max": max((s["push_max_over_h3"] for s in on), default=0.0),
                "constraint_resid_max": max((s["constraint_resid"] for s in on), default=0.0),
                "list": sw}

    def theta_heavy(self, t):
        if not self.iface:
            return []
        s = self.offsets(t)
        return [(self.h - s[0]) / self.h, s[1] / self.h]
