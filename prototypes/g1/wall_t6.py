"""#145 G1 (F 7456711072 (3), B 7456704789; D #518 sec. 78.5 / 77.5 / 77.6, D #145 7457199828; F's decisions on #145):
the minimal wall experiment -- #469's W group (prototypes/g1/formal.run_W: x periodic as cell averages, y point values
between SLIP walls, v = 0 and du/dy = 0) with only the operators replaced:
  x  the periodic T6 (prototypes.g1.ccd_periodic: T6 from one coupled CCD solve) and the library CCD's D2 (as #566);
  y  the wall T6 of D's 78.2 type C (CCD から導いた作用素, closure: the end rows rebuilt from the CCD tuple
     (v, D1 v, D2 v) at the end points), the main form K = R = 10 accp with D's COEFFICIENT TABLE (F: the run uses the
     table named by its SHA-256; A's own construction from #518 77.2 is a tool row, within 1e-3), its adjoint pair
     D = Hc^-1 Dd, G = -Hv^-1 Dd^T, and the viscosity from the pair (D 7457199828: slip = the wall vertices' stress
     tau_0 = tau_N = 0): L_u = D_in G_in (the interior vertex columns / rows), L_v = (G D) on the interior vertices.
Rows: "C10" (the main form), "L" (control: order 111's (L), T4 = I - (h^2/24) D2 with the library's closure, the
walls' rows the identity; Hc = h, Hv_j = h sum_{i=1}^{N-1} T_ij), "C5" (D 7457199828: the narrow form K = R = 5 from
A's own construction -- a record row, no word).
The scheme is NOT CCD itself: T6 is derived from one coupled CCD solve's (f', f'') pair; the y viscosity is the
pair's product (NOT the CCD's D2); the x viscosity is the CCD's D2.
"""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from prototypes import opclass as OC

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "data", "wall_t6_K10R10.json")
TABLE_SHA = "8d972221d19d959c3af37f376accdce95af3b8b4ddd1f3f4884031ff330d85e3"   # D #518 head 15e4eea (#572)
FORMS = ("C10", "L", "C5")
LAM = 1e-3                                      # D 7457199828 (a): ||M4 z||^2 + LAM^2 ||z||^2
J_COLS = 70                                     # (d): the column conditions j = 0..70
N_REF = 256                                     # (d): the reference matrix n = 256 (index units)
NV = 7                                          # (d): Hv unknowns j = 0..6
N_HC = 5                                        # Hc != 1 only on the first 5 rows (the quadrature: 77.2)


def load_table():
    with open(TABLE, "rb") as fh:
        raw = fh.read()
    if hashlib.sha256(raw).hexdigest() != TABLE_SHA:
        raise RuntimeError("D の係数の表の SHA-256 が違う")
    t = json.loads(raw.decode("utf-8"))
    return {k: (np.asarray(t[k], float) if isinstance(t[k], list) else t[k]) for k in
            ("K", "R", "alpha", "beta", "gamma", "hc", "hv")}


def _lib(n, h):
    from basilisk_cupy.discretization import ccd
    return ccd.ccd_matrices(n + 1, h, "extrapolate", "extrapolate")       # called directly (one record per op)


def design(K, R, lam=LAM, n=N_REF, J=J_COLS, nv=NV):
    """A's construction of the type-C coefficients (D #518 77.2 / 78.2, the details D 7457199828 (a)-(d); written from
    the text, D's script not imported): the k = 0..3 moment conditions (rows / L^k, L = R + K; columns 0..J / max(L,
    j)^k; index units; the reference matrix n), min = the least-norm solution from coefficients 0 and Hv = 1; accp:
    the same conditions + Hv fixed at min's value, from min's point on the null space (SVD) minimise the unscaled
    4th moments (rows i < K and columns 0..R + K, target 0) + LAM^2 ||z||^2. Returns the coefficients, Hc, Hv and the
    residuals."""
    lib = _lib(n, 1.0)
    D1, D2 = np.asarray(lib[0], float), np.asarray(lib[1], float)
    base = OC._t6_wall_lib(D1, D2, 1.0)
    hc = np.ones(n)
    hc[:N_HC] = load_table()["hc"][:N_HC]
    c, L, I = np.arange(n) + 0.5, R + K, np.eye(n + 1)
    vecs = [(i, (I[r], D1[r], D2[r])[t]) for i in range(K) for r in range(R + 1) for t in range(3)]
    nc = len(vecs)
    A, b = [], []
    for i in range(K):
        for k in range(4):
            w = (np.arange(n + 1) - c[i]) ** k
            a = np.zeros(nc + nv)
            for q, (ii, v) in enumerate(vecs):
                if ii == i:
                    a[q] = v @ w
            A.append(a / L ** k)
            b.append(((hc[i] if k == 1 else 0.0) - base[i] @ w) / L ** k)
    for j in range(J + 1):
        for k in range(4):
            w = (c - j) ** k
            a = np.array([w[ii] * v[j] for ii, v in vecs] + [0.0] * nv)
            t = -1.0 if (j == 0 and k == 0) else 0.0
            if k == 1:
                if j < nv:
                    a[nc + j] = 1.0
                else:
                    t = -1.0
            A.append(a / max(L, j) ** k)
            b.append((t - base[:, j] @ w) / max(L, j) ** k)
    A, b = np.array(A), np.array(b)
    x0 = np.r_[np.zeros(nc), np.ones(nv)]
    xmin = x0 + np.linalg.lstsq(A, b - A @ x0, rcond=None)[0]
    F = np.zeros((nv, nc + nv))
    F[:, nc:] = np.eye(nv)
    A2, b2 = np.vstack([A, F]), np.r_[b, xmin[nc:]]
    U, S, Vt = np.linalg.svd(A2)
    tol = np.finfo(float).eps * max(A2.shape) * S[0]
    Z = Vt[int((S > tol).sum()):].T
    M, m0 = [], []
    for i in range(K):
        w = (np.arange(n + 1) - c[i]) ** 4
        a = np.zeros(nc + nv)
        for q, (ii, v) in enumerate(vecs):
            if ii == i:
                a[q] = v @ w
        M.append(a)
        m0.append(base[i] @ w)
    for j in range(R + K + 1):
        w = (c - j) ** 4
        M.append(np.array([w[ii] * v[j] for ii, v in vecs] + [0.0] * nv))
        m0.append(base[:, j] @ w)
    M, m0 = np.array(M), np.array(m0)
    G = M @ Z
    z = np.linalg.solve(G.T @ G + lam ** 2 * np.eye(Z.shape[1]), -G.T @ (m0 + M @ xmin))
    x = xmin + Z @ z
    co = x[:nc].reshape(K, R + 1, 3)
    return {"K": K, "R": R, "alpha": co[:, :, 0], "beta": co[:, :, 1], "gamma": co[:, :, 2],
            "hc": hc[:K], "hv": x[nc:], "residual": float(np.abs(A2 @ x - b2).max()),
            "m4": float(np.linalg.norm(m0 + M @ x)), "rank": int((S > tol).sum()), "shape": list(A2.shape)}


def coefficients(form):
    if form == "C10":
        return load_table()
    if form == "C5":
        return design(5, 5)
    raise ValueError(form)


def _type_c(n, co):
    """The dict classify_t6_wall reads: D (= Dd_idx / h), scale 1/h, Hc / Hv (index units), G = -Hv^-1 D^T, the
    material, K, R. The right wall mirrored (-alpha, +beta, -gamma; D 78.2)."""
    h, K, R = 1.0 / n, int(co["K"]), int(co["R"])
    lib = _lib(n, h)
    D1, D2 = np.asarray(lib[0], float), np.asarray(lib[1], float)
    Dd = OC._t6_wall_lib(D1, D2, h)
    I = np.eye(n + 1)
    a, b, g = co["alpha"], co["beta"], co["gamma"]
    for i in range(K):
        for r in range(R + 1):
            Dd[i] += a[i, r] * I[r] + b[i, r] * h * D1[r] + g[i, r] * h * h * D2[r]
            Dd[n - 1 - i] += -a[i, r] * I[n - r] + b[i, r] * h * D1[n - r] - g[i, r] * h * h * D2[n - r]
    Hc, Hv = np.ones(n), np.ones(n + 1)
    hc, hv = np.asarray(co["hc"], float), np.asarray(co["hv"], float)
    Hc[:len(hc)], Hc[n - len(hc):] = hc, hc[::-1]
    Hv[:len(hv)], Hv[n + 1 - len(hv):] = hv, hv[::-1]
    D = Dd / h
    return {"D": D, "scale": 1.0 / h, "h": h, "Hc": Hc, "Hv": Hv, "G": -D.T / Hv[:, None], "lib": lib,
            "lo": "extrapolate", "hi": "extrapolate", "K": K, "R": R}


def wall_pair_c10(n):
    """The main form's y pair (the run's y operator; read by the gate's table row through opclass.call)."""
    return _type_c(n, coefficients("C10"))


def wall_pair_c5(n):
    return _type_c(n, coefficients("C5"))


def pair_l(n):
    """Order 111's (L) (D 7457199828 (3)): T4 = I - (1/24) D2_idx with the walls' rows the identity, Dd = Delta T,
    Hc = 1, Hv_j = sum_{i=1}^{N-1} T_ij (index units; the wall vertices 1/2 + the sum: unused on slip walls)."""
    h = 1.0 / n
    lib = _lib(n, h)
    D2 = np.asarray(lib[1], float) * h * h
    T = np.eye(n + 1) - D2 / 24.0
    T[0], T[n] = np.eye(n + 1)[0], np.eye(n + 1)[n]
    Dl = np.zeros((n, n + 1))
    i = np.arange(n)
    Dl[i, i], Dl[i, i + 1] = -1.0, 1.0
    Dd = Dl @ T
    Hv = T[1:n].sum(axis=0)
    Hv[0], Hv[n] = 0.5 + Hv[0], 0.5 + Hv[n]
    D = Dd / h
    return {"D": D, "scale": 1.0 / h, "h": h, "Hc": np.ones(n), "Hv": Hv, "G": -D.T / Hv[:, None], "T": T}


PAIRS = {"C10": wall_pair_c10, "C5": wall_pair_c5, "L": pair_l}


def y_ops(n, form):
    """(Dy, Gy, Luy, Lvy, Hc, Hv_in): the divergence on the interior vertices, the adjoint gradient on them, the
    viscosity of u (centres) and of v (interior vertices) from the pair, the weights (physical: h x index units)."""
    p = PAIRS[form](n)
    h = p["h"]
    Ddiv = p["D"] / p["Hc"][:, None]                       # Hc^-1 D (D carries 1/h)
    Ggr = p["G"]                                           # -Hv^-1 D^T
    Dy, Gy = Ddiv[:, 1:n], Ggr[1:n, :]
    Luy = Dy @ Gy                                          # slip: tau_0 = tau_N = 0 (D 7457199828)
    Lvy = (Ggr @ Ddiv)[1:n, 1:n]
    return Dy, Gy, Luy, Lvy, h * p["Hc"], h * p["Hv"][1:n]


def x_symbols(n):
    """x: the periodic T6 and the CCD's D2 (one coupled solve; ccd_periodic, as #566), G1's D0 / G0."""
    from prototypes.g1 import ccd_periodic as CP
    d1, d2 = CP.ccd_symbols(n, via_call=False)
    th = 2 * np.pi * np.fft.fftfreq(n)
    h = 1.0 / n
    return {"Tx": CP.t_symbol(n, "T6", via_call=False), "Lx": d2.real, "Dx": (np.exp(1j * th) - 1.0) / h}


def build(n, b, form="C10", border_all=False):
    """walls_sbp.build's per-x-mode stage systems with the operators above (the same block layout and border)."""
    from prototypes.g1.periodic import NU
    X = x_symbols(n)
    Dy, Gy, Luy, Lvy, _, _ = y_ops(n, form)
    m = n - 1
    out, divop = [], []
    for kx in range(n):
        Au = (1 - b * NU * X["Lx"][kx]) * np.eye(n) - b * NU * Luy
        Av = (1 - b * NU * X["Lx"][kx]) * np.eye(m) - b * NU * Lvy
        Cu = X["Dx"][kx] * X["Tx"][kx] * np.eye(n)
        C = np.hstack([Cu, Dy])
        Gm = np.vstack([-np.conj(Cu).T, Gy])
        A = np.zeros((3 * n, 3 * n), complex)
        A[:n, :n] = Au
        A[n:2 * n - 1, n:2 * n - 1] = Av
        A[:2 * n - 1, 2 * n - 1:3 * n - 1] = b * Gm
        A[2 * n - 1:3 * n - 1, :2 * n - 1] = C
        if kx == 0 or border_all:
            A[3 * n - 1, 2 * n - 1:3 * n - 1] = 1.0
            A[2 * n - 1:3 * n - 1, 3 * n - 1] = 1.0
        else:
            A[3 * n - 1, 3 * n - 1] = 1.0
        out.append(np.linalg.inv(A))
        divop.append(C)
    return out, divop


def run(n, steps, sol, form):
    """prototypes/g1/formal.run_W with this file's build (the run loop, the manufactured solution and the readings
    are #469's)."""
    from prototypes.g1 import formal as F
    from prototypes.g1 import walls_sbp as WS
    saved = WS.build
    try:
        WS.build = lambda m, b, border_all=False: build(m, b, form, border_all)
        r = F.run_W(n, steps, sol)
    finally:
        WS.build = saved
    r["form"] = form
    return r


def gate_rows(n=64):
    """The run's operators through the gate: x symbols_t6 and y wall_pair_c10 (both CCD から導いた作用素)."""
    from prototypes.g1 import ccd_periodic as CP
    with OC.trace() as tr:
        OC.call(CP._t6_entry(), n)
        OC.call(_wall_entry(), n)
    rec = OC.space_record(tr)
    return {"status": OC.gate_space(rec, "CCD から導いた作用素")[0], "class": rec["space_operator_class"], "record": rec}


def _wall_entry():
    """wall_pair_c10 from the imported module (under python -m this file is __main__: #566's lesson)."""
    import importlib
    return importlib.import_module("prototypes.g1.wall_t6").wall_pair_c10
