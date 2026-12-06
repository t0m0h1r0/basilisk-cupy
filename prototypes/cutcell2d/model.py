"""#145 G6, plan A' stage 1 (F; D's #518 74, head 86e1c14): the cut-cell form with per-phase sub-cells -- geometry,
operators and the manufactured solution. A's prototype (written from D's text, not from D's scripts).

The problem run: SCALAR DIFFUSION (div(beta grad u) = s), periodic unit square, fixed grid, still straight interfaces,
no transport. Not the pressure projection (D 74.9: a diffusion result is not a projection result).

Form (D 74.1): every cell cut by an interface line is split into two convex polygons (sub-cells), each with its own
scalar phi; every face crossed by the interface carries one flux per phase part; the interface segment in a cut cell
carries one flux (common to both phases). Fluxes F are integrals of beta grad u . nu over a segment, oriented +x / +y /
+grad psi. Operators: D (sub-cell sums of outward fluxes), the flux mass M = sum_P M_P with
  M_P = (1/(beta_P |P|)) R_P R_P^T + gamma_P (I - N_P (N_P^T N_P)^-1 N_P^T),  N_P[f] = |f| nu_f,  R_P[f] = x_f - x_P,
gamma_P = gfac / (2 beta_P) on cut sub-cells (D: the scalar gamma = 1/(2 beta_P), fixed at stage 1); an uncut square
keeps gamma = 1/(2 beta) (diagonal: the 2-point flux). Equations: M F + D^T phi = 0, D F = f, i.e. K phi = -f with
K = D M^-1 D^T. The right side f = the exact flux's sub-cell sums (only the flux equation's error shows).
Interfaces: psi = p x + q y (integers p, q), the lines psi = k + xi0 and psi = k + xi1; phase "+" (beta = r) where
frac(psi) is in (xi0, xi1), "-" (beta = 1) elsewhere. Manufactured: u = V(psi) cos(2 pi w), w = -q x + p y,
beta V' = sin(2 pi psi) + c0 (V and beta V' continuous, V periodic): the 1-D solution of #555 along psi.
"""

from __future__ import annotations

import math

import numpy as np

try:                                                   # the sparse solve (large grids); dense numpy otherwise
    import scipy.sparse as sp
except ImportError:                                    # pragma: no cover
    sp = None

EDGE_TOL = 1e-9                                         # x h: an edge on a cell face (clipped points carry roundoff)
GL_X, GL_W = np.polynomial.legendre.leggauss(6)        # segment quadrature (exact for the smooth pieces to roundoff)


class Geo:
    """The interface family: psi = p x + q y, levels k + xi0 / k + xi1 (``levels`` overrides: a single line psi = c,
    phase "+" where psi > c, not periodic in psi -- tool rows)."""

    def __init__(self, p, q, xi0, xi1, r, levels=None):
        self.p, self.q, self.xi0, self.xi1, self.r = p, q, xi0, xi1, r
        self.single = levels
        self.gn = math.hypot(p, q)

    def psi(self, x, y):
        return self.p * x + self.q * y

    def plus(self, s):
        if self.single is not None:
            return s > self.single
        f = s - math.floor(s)
        return self.xi0 < f < self.xi1

    def beta(self, s):
        return self.r if self.plus(s) else 1.0

    def cuts(self, lo, hi):
        """The levels strictly inside (lo, hi)."""
        if self.single is not None:
            return [self.single] if lo < self.single < hi else []
        out = []
        for xi in (self.xi0, self.xi1):
            k = math.floor(lo - xi)
            while k + xi < hi:
                if lo < k + xi < hi:
                    out.append(k + xi)
                k += 1
        return out

    def dist(self, x, y):
        """Distance to the nearest interface line."""
        s = self.psi(x, y)
        if self.single is not None:
            return np.abs(s - self.single) / self.gn
        d = [np.abs((s - xi) - np.round(s - xi)) for xi in (self.xi0, self.xi1)]
        return np.minimum(d[0], d[1]) / self.gn


def _clip(poly, g, c, keep_below):
    """Sutherland-Hodgman: the part of the convex polygon with psi < c (keep_below) or psi > c."""
    out = []
    n = len(poly)
    sg = 1.0 if keep_below else -1.0
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        sa, sb = sg * (g.psi(*a) - c), sg * (g.psi(*b) - c)
        if sa <= 0:
            out.append(a)
        if (sa < 0 < sb) or (sb < 0 < sa):
            t = sa / (sa - sb)
            out.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
    return out


def _area_centroid(poly):
    A = cx = cy = 0.0
    n = len(poly)
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        A += cr
        cx += (x0 + x1) * cr
        cy += (y0 + y1) * cr
    A *= 0.5
    return A, (cx / (6 * A), cy / (6 * A))


class Mesh:
    """Sub-cells, flux DOFs (keyed), D, M; ``n`` cells per side, periodic."""

    def __init__(self, n, g, gfac=1.0, drop_interface=False, gfac_all=False):
        self.n, self.g, self.h, self.gfac, self.gfac_all = n, g, 1.0 / n, gfac, gfac_all
        h = self.h
        self.dof = {}                      # key -> index
        self.dof_seg = []                  # (a, b, orient unit vector) per DOF
        self.cells = []                    # per sub-cell: dict(area, xc, beta, cell, cut, edges=[(dof, s, len, nu, mid)])
        self.dropped = set()
        for i in range(n):
            for j in range(n):
                self._cell(i, j, drop_interface)
        self.nP, self.nF = len(self.cells), len(self.dof_seg)
        cnt = np.zeros(self.nF, int)
        for c in self.cells:
            for e in c["edges"]:
                cnt[e[0]] += 1
        if g.single is None and not np.all(cnt == 2):  # every flux leaves one sub-cell and enters one (periodic;
            # the single-line tool meshes are not periodic in psi: their wrap faces are read nowhere)
            raise ValueError("mesh: a flux DOF is not shared by exactly 2 sub-cells (%s)" % sorted(set(cnt.tolist())))

    def _face_key(self, a, b, orient):
        """A segment on a grid face: key (orientation, face, phase of its midpoint), periodic-wrapped."""
        h, n = self.h, self.n
        m = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        if orient == "x":
            fi, fj = int(round(a[0] / h)) % n, int(math.floor(min(a[1], b[1]) / h + 1e-9)) % n
        else:
            fj, fi = int(round(a[1] / h)) % n, int(math.floor(min(a[0], b[0]) / h + 1e-9)) % n
        return (orient, fi, fj, self.g.plus(self.g.psi(*m)))

    def _get(self, key, a, b, ov):
        if key not in self.dof:
            self.dof[key] = len(self.dof_seg)
            self.dof_seg.append((a, b, ov))
        return self.dof[key]

    def _cell(self, i, j, drop_interface):
        g, h = self.g, self.h
        x0, y0 = i * h, j * h
        sq = [(x0, y0), (x0 + h, y0), (x0 + h, y0 + h), (x0, y0 + h)]
        ps = [g.psi(*v) for v in sq]
        cs = g.cuts(min(ps), max(ps))
        if len(cs) > 1:
            raise ValueError("two interface lines in one cell (%d, %d)" % (i, j))
        polys = [sq] if not cs else [_clip(sq, g, cs[0], True), _clip(sq, g, cs[0], False)]
        for poly in polys:
            A, xc = _area_centroid(poly)
            beta = g.beta(g.psi(*xc))
            edges = []
            m = len(poly)
            for k in range(m):
                a, b = poly[k], poly[(k + 1) % m]
                L = math.hypot(b[0] - a[0], b[1] - a[1])
                if L <= 1e-15 * h:
                    continue
                nu = ((b[1] - a[1]) / L, -(b[0] - a[0]) / L)      # outward for a counter-clockwise polygon
                mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
                if abs(a[0] - b[0]) < EDGE_TOL * h and (abs(a[0] - x0) < EDGE_TOL * h or abs(a[0] - x0 - h) < EDGE_TOL * h):
                    key, ov = self._face_key(a, b, "x"), (1.0, 0.0)
                elif abs(a[1] - b[1]) < EDGE_TOL * h and (abs(a[1] - y0) < EDGE_TOL * h or abs(a[1] - y0 - h) < EDGE_TOL * h):
                    key, ov = self._face_key(a, b, "y"), (0.0, 1.0)
                else:                                              # the interface segment
                    key, ov = ("G", i, j), (g.p / g.gn, g.q / g.gn)
                    if drop_interface:
                        self.dropped.add(key)
                        continue
                d = self._get(key, a, b, ov)
                s = 1.0 if nu[0] * ov[0] + nu[1] * ov[1] > 0 else -1.0
                edges.append((d, s, L, nu, mid))
            self.cells.append({"area": A, "xc": xc, "beta": beta, "cell": (i, j), "cut": bool(cs), "edges": edges,
                               "poly": poly})

    def gamma(self, c):
        return (self.gfac if (c["cut"] or self.gfac_all) else 1.0) / (2.0 * c["beta"])

    def M_P(self, c):
        E = c["edges"]
        N = np.array([[L * nu[0], L * nu[1]] for (_, _, L, nu, _) in E])
        R = np.array([[mid[0] - c["xc"][0], mid[1] - c["xc"][1]] for (_, _, _, _, mid) in E])
        if not c["cut"] and self.gamma(c) == 1.0 / (2.0 * c["beta"]):
            # an uncut square with gamma = 1/(2 beta): exactly diag(1/(2 beta)) (D 74.1); the general formula gives it
            # up to cancellation roundoff (~1e-13), which would hide the 1 x 1 mass of its faces (stage 1b)
            return np.eye(len(E)) * self.gamma(c), N, R
        Pn = N @ np.linalg.solve(N.T @ N, N.T)
        return (R @ R.T) / (c["beta"] * c["area"]) + self.gamma(c) * (np.eye(len(E)) - Pn), N, R

    def operators(self, dense=None):
        """(D, M): D[P, f] = s, M = sum_P S M_P S. Sparse (scipy) unless ``dense`` or scipy is missing."""
        Dr, Dc, Dv, Mr, Mc, Mv = [], [], [], [], [], []
        for P, c in enumerate(self.cells):
            MP = self.M_P(c)[0]
            idx = [e[0] for e in c["edges"]]
            sg = np.array([e[1] for e in c["edges"]])
            for e in c["edges"]:
                Dr.append(P)
                Dc.append(e[0])
                Dv.append(e[1])
            MS = MP * np.outer(sg, sg)
            for a in range(len(idx)):
                for b in range(len(idx)):
                    Mr.append(idx[a])
                    Mc.append(idx[b])
                    Mv.append(MS[a, b])
        if dense or sp is None:
            D = np.zeros((self.nP, self.nF))
            np.add.at(D, (Dr, Dc), Dv)
            M = np.zeros((self.nF, self.nF))
            np.add.at(M, (Mr, Mc), Mv)
            return D, M
        D = sp.csr_matrix((Dv, (Dr, Dc)), shape=(self.nP, self.nF))
        M = sp.csr_matrix((Mv, (Mr, Mc)), shape=(self.nF, self.nF))
        M.eliminate_zeros()                            # the exact zeros of diagonal M_P are not stored
        return D, M

    def volumes(self):
        return np.array([c["area"] for c in self.cells])

    def centroids(self):
        return np.array([c["xc"] for c in self.cells])


# ---- the manufactured solution (V along psi, cos along w) ----
class Exact:
    def __init__(self, g):
        self.g = g
        x0, x1, r = g.xi0, g.xi1, g.r
        Lp = x1 - x0
        ip = (-math.cos(2 * math.pi * x1) + math.cos(2 * math.pi * x0)) / (2 * math.pi)
        self.c0 = -(ip / r - ip) / (Lp / r + 1.0 - Lp)

    def _P(self, z):
        return (1.0 - np.cos(2 * np.pi * z)) / (2 * np.pi) + self.c0 * z

    def V(self, s):
        g = self.g
        z = s - np.floor(s)
        P0, P1 = self._P(g.xi0), self._P(g.xi1)
        return np.where(z <= g.xi0, self._P(z), np.where(z <= g.xi1, P0 + (self._P(z) - P0) / g.r,
                                                          P0 + (P1 - P0) / g.r + self._P(z) - P1))

    def u(self, x, y):
        g = self.g
        return self.V(g.psi(x, y)) * np.cos(2 * np.pi * (-g.q * x + g.p * y))

    def flux(self, x, y, beta):
        """beta grad u (beta: the side's coefficient; on the interface the normal part is the same either side)."""
        g = self.g
        s, w = g.psi(x, y), -g.q * x + g.p * y
        W = np.sin(2 * np.pi * s) + self.c0
        cw, sw = np.cos(2 * np.pi * w), np.sin(2 * np.pi * w)
        fx = W * cw * g.p - 2 * np.pi * beta * self.V(s) * sw * (-g.q)
        fy = W * cw * g.q - 2 * np.pi * beta * self.V(s) * sw * g.p
        return fx, fy

    def seg_flux(self, a, b, nu, beta):
        """The integral of beta grad u . nu over the segment a -> b (Gauss-Legendre, 6 points)."""
        t = 0.5 * (GL_X + 1.0)
        x = a[0] + t * (b[0] - a[0])
        y = a[1] + t * (b[1] - a[1])
        fx, fy = self.flux(x, y, beta)
        L = math.hypot(b[0] - a[0], b[1] - a[1])
        return 0.5 * L * float(np.sum(GL_W * (fx * nu[0] + fy * nu[1])))


def exact_fluxes(mesh, ex):
    """(F* per DOF in its orientation, f per sub-cell: the outward exact flux sums). Vectorised: every (sub-cell,
    edge) at once, the same 6-point Gauss-Legendre rule as Exact.seg_flux."""
    P_, d_, s_, ax, ay, bx, by, nx, ny, be = [], [], [], [], [], [], [], [], [], []
    for P, c in enumerate(mesh.cells):
        for (d, s, L, nu, mid), seg in zip(c["edges"], _edge_segments(c)):
            P_.append(P)
            d_.append(d)
            s_.append(s)
            ax.append(seg[0][0])
            ay.append(seg[0][1])
            bx.append(seg[1][0])
            by.append(seg[1][1])
            nx.append(nu[0])
            ny.append(nu[1])
            be.append(c["beta"])
    ax, ay, bx, by, nx, ny, be = map(np.array, (ax, ay, bx, by, nx, ny, be))
    t = 0.5 * (GL_X + 1.0)
    X = ax[:, None] + t[None, :] * (bx - ax)[:, None]
    Y = ay[:, None] + t[None, :] * (by - ay)[:, None]
    fx, fy = ex.flux(X, Y, be[:, None])
    L = np.hypot(bx - ax, by - ay)
    v = 0.5 * L * np.sum(GL_W[None, :] * (fx * nx[:, None] + fy * ny[:, None]), axis=1)
    F = np.zeros(mesh.nF)
    f = np.zeros(mesh.nP)
    np.add.at(f, np.array(P_), v)
    F[np.array(d_)] = np.array(s_) * v
    return F, f


def _edge_segments(c):
    """The (a, b) of every kept edge, in the order of c["edges"]."""
    out = []
    poly = c["poly"]
    m = len(poly)
    mids = [e[4] for e in c["edges"]]
    segs = {}
    for k in range(m):
        a, b = poly[k], poly[(k + 1) % m]
        segs[((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)] = (a, b)
    for mid in mids:
        out.append(segs[mid])
    return out


def solve(mesh, f, ex=None, perturb=None, perturbs=()):
    """The saddle system [[M, D^T], [D, 0]] [F; phi] = [0; f], phi's area-weighted mean fixed to the exact one (or 0)
    by a multiplier on every sub-cell equation. Returns (phi, F, residual); with ``perturbs`` (right-side additions,
    the same factorisation) also the list of their (phi, F, residual)."""
    D, M = mesh.operators()
    V = mesh.volumes()
    nP, nF = mesh.nP, mesh.nF
    xc = mesh.centroids()
    mean = float(V @ ex.u(xc[:, 0], xc[:, 1])) if ex is not None else 0.0
    rhs0 = np.r_[np.zeros(nF), f, mean]
    rhss = [rhs0 if perturb is None else rhs0 + perturb] + [rhs0 + q for q in perturbs]
    if sp is None or isinstance(D, np.ndarray):
        A = np.zeros((nF + nP + 1, nF + nP + 1))
        A[:nF, :nF] = M
        A[:nF, nF:nF + nP] = D.T
        A[nF:nF + nP, :nF] = D
        A[nF:nF + nP, -1] = 1.0
        A[-1, nF:nF + nP] = V
        sols = [np.linalg.solve(A, r) for r in rhss]
    else:
        sols = _solve_reduced(D, M, V, rhss, nF, nP)
        A = sp.bmat([[M, D.T, None], [D, None, sp.csr_matrix(np.ones((nP, 1)))],
                     [None, sp.csr_matrix(V.reshape(1, -1)), None]], format="csr")
    out = [(x[nF:nF + nP], x[:nF], float(np.abs(A @ x - r).max() / max(np.abs(r).max(), 1e-300)))
           for x, r in zip(sols, rhss)]
    return out[0] if not perturbs else (out[0], out[1:])


def _solve_reduced(D, M, V, rhss, nF, nP):
    """The same saddle system, the fluxes with a 1 x 1 mass block (faces between two uncut cells: M diagonal, no
    coupling) eliminated first: F_u = -M_uu^-1 D_u^T phi (rhs of the flux rows is 0). A direct sparse LU (splu,
    COLAMD) of [[M_bb, D_b^T, 0], [D_b, -D_u M_uu^-1 D_u^T, 1], [0, V^T, 0]], factorised once; then F_u back."""
    from scipy.sparse.linalg import splu
    M = M.tocsr()
    nnz_row = np.diff(M.indptr)
    diag = M.diagonal()
    single = (nnz_row == 1) & (diag != 0)
    u_idx, b_idx = np.flatnonzero(single), np.flatnonzero(~single)
    Dc = D.tocsc()
    Du, Db = Dc[:, u_idx], Dc[:, b_idx]
    Ku = Du @ sp.diags(1.0 / diag[u_idx]) @ Du.T
    Mbb = M[b_idx][:, b_idx]
    one = sp.csr_matrix(np.ones((nP, 1)))
    A = sp.bmat([[Mbb, Db.T, None], [Db, -Ku, one], [None, sp.csr_matrix(V.reshape(1, -1)), None]], format="csc")
    lu = splu(A, permc_spec="COLAMD")
    nb = b_idx.size
    out = []
    for rhs in rhss:
        if np.any(rhs[:nF][u_idx] != 0):
            raise ValueError("the reduced solve needs a zero right side on the eliminated flux rows")
        x = lu.solve(np.r_[rhs[:nF][b_idx], rhs[nF:]])
        sol = np.empty(nF + nP + 1)
        sol[b_idx] = x[:nb]
        sol[nF:] = x[nb:]
        sol[u_idx] = -(Du.T @ sol[nF:nF + nP]) / diag[u_idx]
        out.append(sol)
    return out


def K_matrix(mesh):
    """K = D M^-1 D^T as a dense array, M^-1 applied by a sparse LU of M (scipy) -- the same K as K_dense, for N = 64."""
    if sp is None:
        return K_dense(mesh)[0]
    from scipy.sparse.linalg import splu
    D, M = mesh.operators()
    X = splu(M.tocsc()).solve(D.T.toarray())
    K = D @ X
    return np.asarray(K)


def K_dense(mesh):
    Dd, Md = mesh.operators(dense=True)
    return Dd @ np.linalg.solve(Md, Dd.T), Dd, Md


def K_reference(n, g):
    """The 2-point form on whole cells (beta by the cell centre's phase, harmonic mean across a face): 5-point."""
    h = 1.0 / n
    b = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            b[i, j] = g.beta(g.psi((i + 0.5) * h, (j + 0.5) * h))
    K = np.zeros((n * n, n * n))
    idx = lambda i, j: (i % n) * n + (j % n)          # noqa: E731
    for i in range(n):
        for j in range(n):
            for (di, dj) in ((1, 0), (0, 1)):
                bi = b[(i + di) % n, (j + dj) % n]
                t = 2 * b[i, j] * bi / (b[i, j] + bi)
                a, c = idx(i, j), idx(i + di, j + dj)
                K[a, a] += t
                K[c, c] += t
                K[a, c] -= t
                K[c, a] -= t
    return K
