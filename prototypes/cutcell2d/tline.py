"""#145 G6 plan A' stage 1b (F 7453028761; D's #518 74.6, head 44f5c3a): the line-wise T in the cut-cell form.

D's rule (74.6 "線ごとの T の入れ方"): on every grid line, the faces between two uncut cells of the same phase that
follow one another form a block (faces touching a cut cell are not in a block: T = 1 there); in a block of m faces
T = I - (h^2/24) D2, D2 the 2nd derivative of the library's CCD (ccd_matrices(m, h, extrapolate, extrapolate)),
b = 1 / (T^T R) with R the assembled mass diagonal of those faces (1/beta), the block's flux F~ = -b o T^T (D^T phi),
its divergence T F~; blocks with m < 6 keep T = I. A whole periodic line with no cut cell (only in the control (1, 0))
uses the periodic CCD (D's text names the bounded run only: A's choice, stated in the record).

Sparse form (no dense T in the matrix): the CCD system is M_c [f'; f''] = R_c f (banded), D2 = S M_c^-1 R_c. With
z: M_c^T z = S^T g (g = D^T phi on the block) and y: M_c y = R_c F~,
    T^T g = g - (h^2/24) R_c^T z,   T F~ = F~ - (h^2/24) S y.
M_c, R_c are built with the library's own coefficients and closure rows (basilisk_cupy.discretization.ccd: ALPHA1 ...,
_closure_rows), and every block checks S M_c^-1 R_c against ccd_matrices called through prototypes.opclass.call
(the gate reads that call) to 1e-12 (relative): a mismatch stops.
"""

from __future__ import annotations

import numpy as np

from prototypes import opclass as OC
from prototypes.cutcell2d import model as Mo

MIN_BLOCK = 6                                  # D: blocks with m < 6 keep T = I


def ccd_system(m, h, periodic):
    """(M_c, R_c) of the library's CCD along one line of m points (the same rows as ccd.ccd_matrices)."""
    from basilisk_cupy.discretization import ccd
    from basilisk_cupy.boundary import LOWER, UPPER
    M = np.zeros((2 * m, 2 * m))
    R = np.zeros((2 * m, m))
    datum = np.zeros((2 * m, 2))
    for k in range(m) if periodic else range(1, m - 1):
        km, kp = (k - 1) % m, (k + 1) % m
        i, j = 2 * k, 2 * k + 1
        M[i, i] = 1.0
        M[i, 2 * km] += ccd.ALPHA1
        M[i, 2 * kp] += ccd.ALPHA1
        M[i, 2 * km + 1] += ccd.B1 * h
        M[i, 2 * kp + 1] -= ccd.B1 * h
        R[i, kp] += ccd.A1 / h
        R[i, km] -= ccd.A1 / h
        M[j, j] = 1.0
        M[j, 2 * km + 1] += ccd.BETA2
        M[j, 2 * kp + 1] += ccd.BETA2
        M[j, 2 * km] += ccd.B2 / h
        M[j, 2 * kp] -= ccd.B2 / h
        R[j, km] += ccd.A2 / h ** 2
        R[j, kp] += ccd.A2 / h ** 2
        R[j, k] -= 2 * ccd.A2 / h ** 2
    if not periodic:
        ccd._closure_rows(M, R, datum[:, 0], ccd.EXTRAPOLATE, LOWER, m, h)
        ccd._closure_rows(M, R, datum[:, 1], ccd.EXTRAPOLATE, UPPER, m, h)
    return M, R


_CHECKED = {}


def checked_system(m, h, periodic):
    """ccd_system, checked once per (m, h, periodic) against the library's D2 (called through the gate's call)."""
    key = (m, round(h, 15), periodic)
    if key not in _CHECKED:
        from basilisk_cupy.discretization import ccd
        Mc, Rc = ccd_system(m, h, periodic)
        side = "periodic" if periodic else "extrapolate"
        D2 = OC.call(ccd.ccd_matrices, m, h, side, side)[1]
        mine = np.linalg.solve(Mc, Rc)[1::2]
        err = float(np.abs(mine - D2).max() / np.abs(D2).max())
        if err > 1e-12:
            raise ValueError("the CCD system does not reproduce the library's D2 (m = %d): %.2e" % (m, err))
        T = np.eye(m) - (h * h / 24.0) * D2
        _CHECKED[key] = (Mc, Rc, T, err)
    return _CHECKED[key]


def blocks(mesh):
    """The blocks: [(orient, line, [dof, ...] in order along the line, periodic)] of faces between two uncut cells of
    the same phase; runs shorter than MIN_BLOCK are returned apart (T = I)."""
    n = mesh.n
    cutcell = {}
    phase = {}
    for c in mesh.cells:
        cutcell[c["cell"]] = cutcell.get(c["cell"], False) or c["cut"]
        if not c["cut"]:
            phase[c["cell"]] = c["beta"]
    out, short = [], []
    for orient in ("x", "y"):
        for line in range(n):
            ok, dofs = [], []
            for k in range(n):
                if orient == "x":                  # face at x = k h, row `line`: cells (k-1, line), (k, line)
                    a, b = ((k - 1) % n, line), (k, line)
                    fkey = ("x", k, line)
                else:                              # face at y = k h, column `line`: cells (line, k-1), (line, k)
                    a, b = (line, (k - 1) % n), (line, k)
                    fkey = ("y", line, k)
                good = (not cutcell[a]) and (not cutcell[b]) and phase[a] == phase[b]
                d = mesh.dof.get(fkey + (mesh.g.plus(mesh.g.psi(*_face_mid(orient, k, line, mesh.h))),)) if good else None
                ok.append(good and d is not None)
                dofs.append(d)
            if all(ok):
                out.append((orient, line, dofs, True))
                continue
            start = ok.index(False)                # runs on the circle, starting after a break
            run = []
            for t in range(1, n + 1):
                k = (start + t) % n
                if ok[k]:
                    run.append(dofs[k])
                if (not ok[k] or t == n) and run:
                    (out if len(run) >= MIN_BLOCK else short).append((orient, line, run, False))
                    run = []
    return out, short


def _face_mid(orient, k, line, h):
    return (k * h, (line + 0.5) * h) if orient == "x" else ((line + 0.5) * h, k * h)


def solve_T(mesh, f, ex=None, perturbs=()):
    """The cut-cell form with the line-wise T on the blocks (sparse; one LU). Returns (phi, F, residual) and, with
    ``perturbs`` (right-side additions on the sub-cell rows), their list. F is the face flux (T F~ on the blocks)."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    D, M = mesh.operators()
    D = D.tocsc()
    M = M.tocsr()
    V = mesh.volumes()
    nP, nF, h = mesh.nP, mesh.nF, mesh.h
    blks, _ = blocks(mesh)
    in_blk = np.zeros(nF, bool)
    for (_, _, dofs, _) in blks:
        in_blk[dofs] = True
    diag = M.diagonal()
    single = (np.diff(M.indptr) == 1) & (diag != 0)       # faces between uncut squares: a 1 x 1 mass (exact)
    s_idx = np.flatnonzero(single & ~in_blk)               # T = I faces with a 1 x 1 mass: eliminated
    b_idx = np.flatnonzero(~single)                        # the band (cut-cell) faces: kept with M
    assert not np.any(in_blk & ~single), "a block face with a coupled mass"
    Ds, Db = D[:, s_idx], D[:, b_idx]
    Ks = Ds @ sp.diags(1.0 / diag[s_idx]) @ Ds.T
    # per block: F~ (m), z (2m), y (2m)
    rows, cols, vals = [], [], []
    k_dofs, binfo = [], []
    off_ = 0
    for (_, _, dofs, per) in blks:
        m = len(dofs)
        Mc, Rc, T, _ = checked_system(m, h, per)
        Rf = diag[dofs]
        bb = 1.0 / (T.T @ Rf)
        binfo.append((off_, m, dofs, Mc, Rc, T, bb))
        k_dofs += list(dofs)
        off_ += 5 * m
    nk = off_
    # unknown layout: [F_b (nb) | aux (nk) | phi (nP) | lam]
    nb = b_idx.size
    o_aux, o_phi, o_lam = nb, nb + nk, nb + nk + nP
    Ntot = o_lam + 1
    parts = []                                             # (row offset, col offset, matrix)

    def put(r0, c0, X):
        X = sp.coo_matrix(X)
        parts.append((X.row + r0, X.col + c0, X.data))
    Mb = M[b_idx][:, b_idx].tocoo()
    put(0, 0, Mb)
    put(0, o_phi, Db.T)
    put(o_phi, 0, Db)
    put(o_phi, o_phi, -Ks)
    put(o_phi, o_lam, np.ones((nP, 1)))
    put(o_lam, o_phi, V.reshape(1, -1))
    c = h * h / 24.0
    for (o, m, dofs, Mc, Rc, T, bb) in binfo:
        iF, iz, iy = o_aux + o, o_aux + o + m, o_aux + o + 3 * m
        Dk = D[:, dofs]                                     # nP x m
        S = sp.csr_matrix((np.ones(m), (np.arange(m), 2 * np.arange(m) + 1)), shape=(m, 2 * m))
        put(iF, iF, sp.diags(1.0 / bb))                     # F~ rows: diag(1/b) F~ + D_k^T phi - c R_c^T z = 0
        put(iF, o_phi, Dk.T)
        put(iF, iz, -c * Rc.T)
        put(iz, iz, Mc.T)                                   # z rows: M_c^T z - S^T D_k^T phi = 0
        put(iz, o_phi, -(S.T @ Dk.T))
        put(iy, iy, Mc)                                     # y rows: M_c y - R_c F~ = 0
        put(iy, iF, -Rc)
        put(o_phi, iF, Dk)                                  # divergence: + D_k (F~ - c S y)
        put(o_phi, iy, -c * (Dk @ S))
    r_ = np.concatenate([p_[0] for p_ in parts])
    c_ = np.concatenate([p_[1] for p_ in parts])
    v_ = np.concatenate([p_[2] for p_ in parts])
    A = sp.csc_matrix((v_, (r_, c_)), shape=(Ntot, Ntot))
    lu = splu(A, permc_spec="COLAMD")
    xc = mesh.centroids()
    mean = float(V @ ex.u(xc[:, 0], xc[:, 1])) if ex is not None else 0.0
    out = []
    for q in [None] + list(perturbs):
        rhs = np.zeros(Ntot)
        rhs[o_phi:o_phi + nP] = f + (0.0 if q is None else q)
        rhs[o_lam] = mean
        x = lu.solve(rhs)
        res = float(np.abs(A @ x - rhs).max() / max(np.abs(rhs).max(), 1e-300))
        phi = x[o_phi:o_phi + nP]
        F = np.zeros(nF)
        F[b_idx] = x[:nb]
        F[s_idx] = -(Ds.T @ phi) / diag[s_idx]
        for (o, m, dofs, Mc, Rc, T, bb) in binfo:
            Ft = x[o_aux + o:o_aux + o + m]
            y = x[o_aux + o + 3 * m:o_aux + o + 5 * m]
            F[dofs] = Ft - c * y[1::2]
        out.append((phi, F, res))
    info = {"blocks": len(blks), "short": len(blocks(mesh)[1]), "b_min": float(min(bb.min() for *_, bb in binfo))
            if binfo else None}
    return (out[0], info) if not perturbs else (out[0], out[1:], info)
