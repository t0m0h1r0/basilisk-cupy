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


GMRES_RTOL = 1e-12                             # E v2D-1b-1.1 1 (#145 7458601419): |Ax - b| / |b| <= 1e-12 (GMRES's 2-norm)
GMRES_RESTART = 100
GMRES_MAXITER = 20                             # restarts: at most 2000 iterations; a case at the cap is not read


def solve_T(mesh, f, ex=None, perturbs=(), border="lam", order="COLAMD", method="direct"):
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

    parts_c = []                                           # the c-terms (T's h^2/24 parts): out of the preconditioner

    def put(r0, c0, X, cterm=False):
        X = sp.coo_matrix(X)
        (parts_c if cterm else parts).append((X.row + r0, X.col + c0, X.data))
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
        put(iF, iz, -c * Rc.T, True)
        put(iz, iz, Mc.T)                                   # z rows: M_c^T z - S^T D_k^T phi = 0
        put(iz, o_phi, -(S.T @ Dk.T))
        put(iy, iy, Mc)                                     # y rows: M_c y - R_c F~ = 0
        put(iy, iF, -Rc)
        put(o_phi, iF, Dk)                                  # divergence: + D_k (F~ - c S y)
        put(o_phi, iy, -c * (Dk @ S), True)
    def assemble(ps):
        r_ = np.concatenate([p_[0] for p_ in ps])
        c_ = np.concatenate([p_[1] for p_ in ps])
        v_ = np.concatenate([p_[2] for p_ in ps])
        return sp.csc_matrix((v_, (r_, c_)), shape=(Ntot, Ntot))
    A0 = assemble(parts)                                   # T's c-terms off: the stage-1-like core + one-way aux
    A = assemble(parts + parts_c) if parts_c else A0
    A_full = A
    if method == "reduced":
        return _solve_reduced(M, D, b_idx, s_idx, binfo, Ds, diag, nP, nF, h, f, perturbs, mesh, ex, V, blks)
    if method == "gmres":
        return _solve_gmres(A, A0, binfo, o_aux, o_phi, o_lam, nb, nP, nF, Ntot, f, perturbs, mesh, ex, V, D, diag,
                            s_idx, b_idx, Ds, h, blks)
    if border == "pin":                    # no dense border: phi_0's row replaced by phi_0 = 0, the mean added after
        keep = np.ones(Ntot, bool)
        keep[o_lam] = False
        A = A[keep][:, keep].tolil()
        A[o_phi, :] = 0.0
        A[o_phi, o_phi] = 1.0
        A = A.tocsc()
    lu = splu(A, permc_spec=order)
    xc = mesh.centroids()
    mean = float(V @ ex.u(xc[:, 0], xc[:, 1])) if ex is not None else 0.0
    out = []
    for q in [None] + list(perturbs):
        rhs = np.zeros(Ntot)
        rhs[o_phi:o_phi + nP] = f + (0.0 if q is None else q)
        rhs[o_lam] = mean
        if border == "pin":
            lam = rhs[o_phi:o_phi + nP].sum() / nP            # what the border would absorb (the rows' sum / nP)
            r2 = rhs[:o_lam].copy()
            r2[o_phi:o_phi + nP] -= lam
            r2[o_phi] = 0.0
            y = lu.solve(r2)
            y[o_phi:o_phi + nP] += (mean - V @ y[o_phi:o_phi + nP]) / V.sum()
            x = np.r_[y, lam]
            A = A_full
        else:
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


def _solve_gmres(A, A0, binfo, o_aux, o_phi, o_lam, nb, nP, nF, Ntot, f, perturbs, mesh, ex, V, D, diag, s_idx, b_idx,
                 Ds, h, blks):
    """F's plan (A) on #145: GMRES on the full system, preconditioned by the exact inverse of the system with T's
    c-terms removed (A0): its core (the faces F_b, the blocks' F~, phi, lambda) by one sparse LU (the stage-1 size),
    then per block z = M_c^-T (r_z + S^T D_k^T phi), y = M_c^-1 (r_y + R_c F~) (A0's one-way aux rows)."""
    import scipy.linalg as la
    import scipy.sparse.linalg as sla
    core = np.zeros(Ntot, bool)
    core[:nb] = True
    core[o_phi:] = True
    for (o, m, dofs, Mc, Rc, T, bb) in binfo:
        core[o_aux + o:o_aux + o + m] = True
    ci = np.flatnonzero(core)
    lu0 = sla.splu(A0[ci][:, ci].tocsc(), permc_spec="COLAMD")
    facs = {}
    for (o, m, dofs, Mc, Rc, T, bb) in binfo:
        key = (m, id(Mc))
        facs[o] = (la.lu_factor(Mc.T), la.lu_factor(Mc), D[:, dofs].tocsr())

    def prec(r):
        x = np.zeros(Ntot)
        x[ci] = lu0.solve(r[ci])
        phi = x[o_phi:o_phi + nP]
        for (o, m, dofs, Mc, Rc, T, bb) in binfo:
            fz, fy, Dk = facs[o]
            iF, iz, iy = o_aux + o, o_aux + o + m, o_aux + o + 3 * m
            g = Dk.T @ phi
            sg = np.zeros(2 * m)
            sg[1::2] = g
            x[iz:iz + 2 * m] = la.lu_solve(fz, r[iz:iz + 2 * m] + sg)
            x[iy:iy + 2 * m] = la.lu_solve(fy, r[iy:iy + 2 * m] + Rc @ x[iF:iF + m])
        return x
    Mop = sla.LinearOperator((Ntot, Ntot), matvec=prec)
    xc = mesh.centroids()
    mean = float(V @ ex.u(xc[:, 0], xc[:, 1])) if ex is not None else 0.0
    c = h * h / 24.0
    out = []
    for q in [None] + list(perturbs):
        rhs = np.zeros(Ntot)
        rhs[o_phi:o_phi + nP] = f + (0.0 if q is None else q)
        rhs[o_lam] = mean
        its = [0]
        x, flag = sla.gmres(A, rhs, M=Mop, rtol=GMRES_RTOL, atol=0.0, restart=GMRES_RESTART, maxiter=50,
                            callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type="pr_norm")
        res = float(np.abs(A @ x - rhs).max() / max(np.abs(rhs).max(), 1e-300))
        phi = x[o_phi:o_phi + nP]
        F = np.zeros(nF)
        F[b_idx] = x[:nb]
        F[s_idx] = -(Ds.T @ phi) / diag[s_idx]
        for (o, m, dofs, Mc, Rc, T, bb) in binfo:
            F[dofs] = x[o_aux + o:o_aux + o + m] - c * x[o_aux + o + 3 * m:o_aux + o + 5 * m][1::2]
        out.append((phi, F, res))
        if q is None:
            ginfo = {"flag": int(flag), "iterations": its[0], "lam": float(x[o_lam])}
    info = {"blocks": len(blks), "gmres": ginfo}
    return (out[0], info) if not perturbs else (out[0], out[1:], info)


def _solve_reduced(M, D, b_idx, s_idx, binfo, Ds, diag, nP, nF, h, f, perturbs, mesh, ex, V, blks):
    """A' (#145 7458887770): the blocks' aux unknowns eliminated exactly (T applied by per-block banded solves, no
    dense T), the remaining symmetric system on [F_b | phi | lambda]: [[M_b, D_b^T, 0], [D_b, -K_T, 1], [0, V^T, 0]],
    K_T = K_s + sum_k D_k T diag(b) T^T D_k^T; GMRES preconditioned by the same system with T = I on the blocks
    (K_0: b0 = 1 / R_f; one sparse LU of the stage-1 size)."""
    import scipy.linalg as la
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
    c = h * h / 24.0
    Db = D[:, b_idx]
    Mb = M[b_idx][:, b_idx]
    Ks = Ds @ sp.diags(1.0 / diag[s_idx]) @ Ds.T
    K0 = Ks.copy()
    blk = []
    for (o, m, dofs, Mc, Rc, T, bb) in binfo:
        Dk = D[:, dofs].tocsr()
        K0 = K0 + Dk @ sp.diags(1.0 / diag[dofs]) @ Dk.T
        Mcs = sp.csc_matrix(Mc)
        blk.append((Dk, sla.splu(Mcs.T.tocsc()), sla.splu(Mcs), sp.csr_matrix(Rc), bb, m))   # banded: sparse LU
    nb = b_idx.size
    Nr = nb + nP + 1
    A0 = sp.bmat([[Mb, Db.T, None], [Db, -K0, sp.csr_matrix(np.ones((nP, 1)))],
                  [None, sp.csr_matrix(V.reshape(1, -1)), None]], format="csc")
    lu0 = sla.splu(A0, permc_spec="COLAMD")

    def KT(phi):
        y = Ks @ phi
        for (Dk, fzT, fz, Rc, bb, m) in blk:
            g = Dk.T @ phi
            sg = np.zeros(2 * m)
            sg[1::2] = g
            tg = g - c * (Rc.T @ fzT.solve(sg))              # T^T g
            w = bb * tg
            tw = w - c * fz.solve(Rc @ w)[1::2]               # T w
            y += Dk @ tw
        return y

    def mv(x):
        Fb, phi, lam = x[:nb], x[nb:nb + nP], x[-1]
        return np.r_[Mb @ Fb + Db.T @ phi, Db @ Fb - KT(phi) + lam, V @ phi]
    Aop = sla.LinearOperator((Nr, Nr), matvec=mv)
    Mop = sla.LinearOperator((Nr, Nr), matvec=lu0.solve)
    xc = mesh.centroids()
    mean = float(V @ ex.u(xc[:, 0], xc[:, 1])) if ex is not None else 0.0
    out, pinfo = [], []
    for q in [None] + list(perturbs):
        rhs = np.r_[np.zeros(nb), f + (0.0 if q is None else q), mean]
        its = [0]
        x, flag = sla.gmres(Aop, rhs, M=Mop, rtol=GMRES_RTOL, atol=0.0, restart=GMRES_RESTART, maxiter=GMRES_MAXITER,
                            callback=lambda _: its.__setitem__(0, its[0] + 1), callback_type="pr_norm")
        rr = mv(x) - rhs
        res = float(np.abs(rr).max() / max(np.abs(rhs).max(), 1e-300))
        res2 = float(np.linalg.norm(rr) / max(np.linalg.norm(rhs), 1e-300))
        phi = x[nb:nb + nP]
        F = np.zeros(nF)
        F[b_idx] = x[:nb]
        F[s_idx] = -(Ds.T @ phi) / diag[s_idx]
        for (o, m, dofs, Mc, Rc, T, bb), (Dk, fzT, fz, _, _, _) in zip(binfo, blk):
            g = Dk.T @ phi
            sg = np.zeros(2 * m)
            sg[1::2] = g
            w = -bb * (g - c * (Rc.T @ fzT.solve(sg)))
            F[dofs] = w - c * fz.solve(Rc @ w)[1::2]
        out.append((phi, F, res))
        if q is None:
            ginfo = {"flag": int(flag), "iterations": its[0], "lam": float(x[-1]), "res2": res2}
        else:                                          # E v137-1.2 (d): each draw's end mark (added; nothing else changes)
            pinfo.append({"flag": int(flag), "iterations": its[0], "res": res})
    info = {"blocks": len(blks), "gmres": ginfo, "gmres_perturbs": pinfo}
    return (out[0], info) if not perturbs else (out[0], out[1:], info)


def K_T_dense(mesh):
    """The dense K of the line-wise T form (small meshes; the structure rows): K = D_b M_b^-1 D_b^T + K_s +
    sum_k D_k T diag(b) T^T D_k^T (T dense per block, from checked_system)."""
    D, M = mesh.operators()
    D = D.toarray() if hasattr(D, "toarray") else np.asarray(D)
    M = M.toarray() if hasattr(M, "toarray") else np.asarray(M)
    h, nF = mesh.h, mesh.nF
    blks, _ = blocks(mesh)
    in_blk = np.zeros(nF, bool)
    for (_, _, dofs, _) in blks:
        in_blk[dofs] = True
    rest = np.flatnonzero(~in_blk)
    Mr = M[np.ix_(rest, rest)]
    K = D[:, rest] @ np.linalg.solve(Mr, D[:, rest].T)
    diag = np.diag(M)
    for (_, _, dofs, per) in blks:
        m = len(dofs)
        _, _, T, _ = checked_system(m, h, per)
        bb = 1.0 / (T.T @ diag[dofs])
        Dk = D[:, dofs]
        K += Dk @ T @ np.diag(bb) @ T.T @ Dk.T
    return K, D
