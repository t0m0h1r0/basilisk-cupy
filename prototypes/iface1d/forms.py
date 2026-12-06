"""#145 F 7450042672 / D 7450139148 (#518 55, head 34969ba): 1-D, still interface, the solve stage -- the three forms
D named, on nodes x_i = i h of the periodic [0, 1) with two interfaces (not on nodes). Problem (P): (beta u')' = f,
[u] = 0, [beta u'] = 0 at the interfaces (g = 0), beta piecewise constant.

(a) CCD (coupled): unknowns (u, u', u'') per node. Interior: the library's CCD two rows (Chu-Fan; the constants READ
    from basilisk_cupy.discretization.ccd at the call: ALPHA1, A1, B1, BETA2, A2, B2) + the node equation
    beta u'' = f. At the two nodes next to an interface (j left, j + 1 right) their 4 CCD rows are replaced by
    (a-1)(a-2) the library's extrapolate row I on each side (ccd_coefficients CCD_WALL["extrapolate"]["I"], the end =
    the node next to the interface, inward = the next one; the left side reversed as _closure_rows does),
    (a-3) H-(G) = H+(G), (a-4) beta- H-'(G) = beta+ H+'(G), H the quintic interpolating (u, u', u'') at the side's two
    nodes (j - 1, j) / (j + 1, j + 2).
(b) 基準 (explicit, 2nd order): unknown u. (beta_{i+1/2} (u_{i+1} - u_i) - beta_{i-1/2} (u_i - u_{i-1})) / h^2 = the
    control-volume mean of f over [x_i - h/2, x_i + h/2]; a face cut by the interface takes the resistance mean
    1 / (a / beta- + (1 - a) / beta+) (a the face's share on the - side).
(c) CD (2nd-derivative 4th-order Pade): unknowns (u, u''). Interior: (1/10)(u''_{i-1} + u''_{i+1}) + u''_i =
    (6/5)(u_{i+1} - 2 u_i + u_{i-1}) / h^2 + the node equation. At the two nodes next to an interface the 2 Pade rows
    are replaced by (c-1) L-(G) = L+(G), (c-2) beta- L-'(G) = beta+ L+'(G), L the cubic interpolating (u, u'') at the
    side's two nodes.
The periodic system is singular by a constant: it is bordered -- one more unknown lambda added to every node (or flux)
equation and one more row u_0 = the exact u(0) -- and solved directly; lambda (the discrete compatibility defect, small
with the truncation) is recorded, the residual checked.

The interior row builders ccd_rows / flux2_rows / pade2_rows are the operators the gate (prototypes/opclass) probes:
every solve calls them through opclass.call, so the record holds what was used.
"""

from __future__ import annotations

import numpy as np

from prototypes import opclass as OC


# ---- the interior rows (the operators the gate probes) -------------------------------------------------------------
def ccd_rows(n, h):
    """The library's CCD on a periodic line: (M, R) with M (u', u'') = R u, blocks per node [u', u'']; the constants
    read from the library module at this call."""
    from basilisk_cupy.discretization import ccd as L
    M = np.zeros((2 * n, 2 * n))
    R = np.zeros((2 * n, n))
    for k in range(n):
        km, kp = (k - 1) % n, (k + 1) % n
        i, j = 2 * k, 2 * k + 1
        M[i, i] = 1.0
        M[i, 2 * km] += L.ALPHA1
        M[i, 2 * kp] += L.ALPHA1
        M[i, 2 * km + 1] += L.B1 * h
        M[i, 2 * kp + 1] -= L.B1 * h
        R[i, kp] += L.A1 / h
        R[i, km] -= L.A1 / h
        M[j, j] = 1.0
        M[j, 2 * km + 1] += L.BETA2
        M[j, 2 * kp + 1] += L.BETA2
        M[j, 2 * km] += L.B2 / h
        M[j, 2 * kp] -= L.B2 / h
        R[j, km] += L.A2 / h ** 2
        R[j, kp] += L.A2 / h ** 2
        R[j, k] -= 2 * L.A2 / h ** 2
    return M, R


def pade2_rows(n, h):
    """(M, R) with M u'' = R u: the 2nd-derivative 4th-order Pade, periodic."""
    M = np.zeros((n, n))
    R = np.zeros((n, n))
    for k in range(n):
        km, kp = (k - 1) % n, (k + 1) % n
        M[k, k] = 1.0
        M[k, km] += 0.1
        M[k, kp] += 0.1
        R[k, kp] += 1.2 / h ** 2
        R[k, km] += 1.2 / h ** 2
        R[k, k] -= 2.4 / h ** 2
    return M, R


def flux2_rows(n, h):
    """(M, R) with M u'' = R u: the 2-point flux difference with unit coefficient (M = I), periodic."""
    R = np.zeros((n, n))
    for k in range(n):
        R[k, (k + 1) % n] += 1.0 / h ** 2
        R[k, (k - 1) % n] += 1.0 / h ** 2
        R[k, k] -= 2.0 / h ** 2
    return np.eye(n), R


# ---- interpolation weights at the interface --------------------------------------------------------------------------
def _weights(points, derivs, t):
    """Weights w such that p(t) = w . data and p'(t) = w' . data for the polynomial matching, at each point in
    ``points``, the derivatives 0..derivs-1 (data ordered point by point)."""
    deg = len(points) * derivs
    A = np.zeros((deg, deg))
    r = 0
    for p in points:
        for d in range(derivs):
            for k in range(d, deg):
                A[r, k] = np.prod(range(k - d + 1, k + 1)) * p ** (k - d)
            r += 1
    Ai = np.linalg.inv(A)
    v = np.array([t ** k for k in range(deg)])
    dv = np.array([k * t ** (k - 1) if k else 0.0 for k in range(deg)])
    return v @ Ai, dv @ Ai


# ---- the geometry ------------------------------------------------------------------------------------------------------
class Geometry:
    """Periodic [0, 1), n nodes; interfaces X1 < X2 (not on nodes); beta_in on (X1, X2), beta_out elsewhere."""

    def __init__(self, n, X1, X2, beta_in, beta_out):
        self.n, self.h = n, 1.0 / n
        self.X = (X1, X2)
        x = np.arange(n) * self.h
        self.x = x
        self.inside = (x > X1) & (x < X2)
        self.beta = np.where(self.inside, beta_in, beta_out)
        self.b_in, self.b_out = beta_in, beta_out
        self.J = [int(np.floor(X / self.h)) for X in self.X]          # node j left of each interface
        for X, j in zip(self.X, self.J):
            if abs(X / self.h - round(X / self.h)) < 1e-12:
                raise ValueError("an interface on a node")
            if not (3 <= j <= n - 4):
                raise ValueError("an interface too near the end of the line")
        if self.J[1] - self.J[0] < 4:
            raise ValueError("the phase between the interfaces has fewer than 4 nodes")

    def sides(self, which):
        """(beta on the left of interface ``which``, beta on its right)."""
        return (self.b_out, self.b_in) if which == 0 else (self.b_in, self.b_out)


# ---- the three solves ------------------------------------------------------------------------------------------------
def solve_a(g, f, u0, plain=False):
    n, h = g.n, g.h
    M, R = OC.call(ccd_rows, n, h)
    N = 3 * n                                     # unknowns per node: u, u', u''; the last: lambda
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    U, D1, D2 = (lambda k: 3 * (k % n)), (lambda k: 3 * (k % n) + 1), (lambda k: 3 * (k % n) + 2)
    replaced = set() if plain else {j for j in g.J} | {j + 1 for j in g.J}
    r = 0
    for k in range(n):
        if k not in replaced:
            for row in (2 * k, 2 * k + 1):        # the CCD rows: M (u', u'') - R u = 0
                for c in np.flatnonzero(M[row]):
                    A[r, 3 * (c // 2) + 1 + (c % 2)] += M[row, c]
                for c in np.flatnonzero(R[row]):
                    A[r, U(c)] -= R[row, c]
                r += 1
    from basilisk_cupy.discretization.ccd_coefficients import CCD_WALL
    ri = CCD_WALL["extrapolate"]["I"]
    imp = {t: float(v) for t, v in zip(ri["terms"], ri["implicit"])}
    exp_ = [float(v) for v in ri["explicit"]]
    for w, j in enumerate([] if plain else g.J):
        bl, br = g.sides(w)
        for k0, s in ((j, -1), (j + 1, 1)):       # (a-1)(a-2): row I at the end k0, inward k0 + s
            A[r, D1(k0)] += 1.0
            for (d, kk), v in imp.items():
                col = D1(k0 + s * kk) if d == 1 else D2(k0 + s * kk)
                A[r, col] += v * s ** d * s * h ** (d - 1)
            for kk, v in enumerate(exp_):
                A[r, U(k0 + s * kk)] -= v * s / h
            r += 1
        t = (g.X[w] - j * h) / h                  # the interface in units of h from node j
        wl, dwl = _weights([-1.0, 0.0], 3, t)     # the left side: nodes j - 1, j
        wr, dwr = _weights([1.0, 2.0], 3, t)      # the right side: nodes j + 1, j + 2
        for i, (k, d) in enumerate([(j - 1, 0), (j - 1, 1), (j - 1, 2), (j, 0), (j, 1), (j, 2)]):
            col = 3 * (k % n) + d
            A[r, col] += wl[i] * h ** d           # (a-3) value
            A[r + 1, col] += bl * dwl[i] * h ** d / h
        for i, (k, d) in enumerate([(j + 1, 0), (j + 1, 1), (j + 1, 2), (j + 2, 0), (j + 2, 1), (j + 2, 2)]):
            col = 3 * (k % n) + d
            A[r, col] -= wr[i] * h ** d
            A[r + 1, col] -= br * dwr[i] * h ** d / h
        r += 2
    for k in range(n):                            # the node equations beta u'' + lambda = f
        A[r, D2(k)] = g.beta[k]
        A[r, N] = 1.0
        b[r] = f(g.x[k])
        r += 1
    A[r, U(0)] = 1.0
    b[r] = u0
    assert r + 1 == N + 1
    return _lstsq(A, b), A, 3


def solve_c(g, f, u0, plain=False):
    n, h = g.n, g.h
    M, R = OC.call(pade2_rows, n, h)
    N = 2 * n
    A = np.zeros((N + 1, N + 1))
    b = np.zeros(N + 1)
    replaced = set() if plain else {j for j in g.J} | {j + 1 for j in g.J}
    r = 0
    for k in range(n):
        if k not in replaced:
            for c in np.flatnonzero(M[k]):
                A[r, 2 * c + 1] += M[k, c]
            for c in np.flatnonzero(R[k]):
                A[r, 2 * c] -= R[k, c]
            r += 1
    for w, j in enumerate([] if plain else g.J):
        bl, br = g.sides(w)
        t = (g.X[w] - j * h) / h
        wl, dwl = _weights_ud2([-1.0, 0.0], t)
        wr, dwr = _weights_ud2([1.0, 2.0], t)
        for i, (k, d) in enumerate([(j - 1, 0), (j - 1, 2), (j, 0), (j, 2)]):
            col = 2 * (k % n) + (1 if d == 2 else 0)
            A[r, col] += wl[i] * h ** d
            A[r + 1, col] += bl * dwl[i] * h ** d / h
        for i, (k, d) in enumerate([(j + 1, 0), (j + 1, 2), (j + 2, 0), (j + 2, 2)]):
            col = 2 * (k % n) + (1 if d == 2 else 0)
            A[r, col] -= wr[i] * h ** d
            A[r + 1, col] -= br * dwr[i] * h ** d / h
        r += 2
    for k in range(n):
        A[r, 2 * k + 1] = g.beta[k]
        A[r, N] = 1.0
        b[r] = f(g.x[k])
        r += 1
    A[r, 0] = 1.0
    b[r] = u0
    assert r + 1 == N + 1
    return _lstsq(A, b), A, 2


def _weights_ud2(points, t):
    """The cubic matching (u, u'') at two points: weights for p(t), p'(t) (data per point: u, u'')."""
    A = np.zeros((4, 4))
    r = 0
    for p in points:
        A[r] = [1.0, p, p ** 2, p ** 3]
        A[r + 1] = [0.0, 0.0, 2.0, 6.0 * p]
        r += 2
    Ai = np.linalg.inv(A)
    return np.array([1.0, t, t ** 2, t ** 3]) @ Ai, np.array([0.0, 1.0, 2 * t, 3 * t ** 2]) @ Ai


def face_beta(g):
    """beta on the face i + 1/2 (between nodes i and i + 1): the resistance mean on a cut face."""
    n, h = g.n, g.h
    bf = np.empty(n)
    for i in range(n):
        lo, hi = i * h, (i + 1) * h
        cut = [X for X in g.X if lo < X < hi]
        if cut:
            a = (cut[0] - lo) / h                 # the share on the side of node i
            bi, bj = g.beta[i], g.beta[(i + 1) % n]
            bf[i] = 1.0 / (a / bi + (1 - a) / bj)
        else:
            bf[i] = g.beta[i]
    return bf


def solve_b(g, fmean, u0):
    """fmean(i): the control-volume mean of f over [x_i - h/2, x_i + h/2]."""
    n, h = g.n, g.h
    M, R = OC.call(flux2_rows, n, h)              # the unit-coefficient flux difference (the gate's operator)
    bf = face_beta(g)
    A = np.zeros((n + 1, n + 1))
    b = np.zeros(n + 1)
    for i in range(n):                            # R's row scaled face by face (the same 2-point flux differences)
        ip, im = (i + 1) % n, (i - 1) % n
        A[i, ip] += bf[i] * R[i, ip]
        A[i, im] += bf[im] * R[i, im]
        A[i, i] += -(bf[i] + bf[im]) * R[i, ip]
        A[i, n] = 1.0
        b[i] = fmean(i)
    A[n, 0] = 1.0
    b[n] = u0
    return _lstsq(A, b), A, 1


def _lstsq(A, b):
    """The square bordered system (the last unknown lambda: a constant added to every node / flux equation, the pin
    row u_0 = the exact value): solved directly; the relative residual is returned (lambda is x[-1])."""
    x = np.linalg.solve(A, b)
    res = float(np.abs(A @ x - b).max() / max(np.abs(b).max(), 1e-300))
    return x, res


# ---- the gate's adapters (opclass.TABLE rows for these builders) ---------------------------------------------------
def adapter_ccd_rows(result):
    M, R = result
    T = np.linalg.solve(M, R)
    n = R.shape[1]
    D1, D2 = T[0::2], T[1::2]

    def apply(f):
        return D1 @ f, D2 @ f
    return apply, n


def adapter_d2_rows(result):
    M, R = result
    D2 = np.linalg.solve(M, R)

    def apply(f):
        return None, D2 @ f
    return apply, R.shape[1]


# ---- reading helpers -------------------------------------------------------------------------------------------------
def interface_jumps(form, g, x):
    """(value jump, flux jump) of the side interpolants at each interface from the solved data (form a or c)."""
    n, h = g.n, g.h
    out = []
    for w, j in enumerate(g.J):
        bl, br = g.sides(w)
        t = (g.X[w] - j * h) / h
        if form == "a":
            wl, dwl = _weights([-1.0, 0.0], 3, t)
            wr, dwr = _weights([1.0, 2.0], 3, t)
            dl = [x[3 * (k % n) + d] * h ** d for k in (j - 1, j) for d in range(3)]
            dr = [x[3 * (k % n) + d] * h ** d for k in (j + 1, j + 2) for d in range(3)]
        else:
            wl, dwl = _weights_ud2([-1.0, 0.0], t)
            wr, dwr = _weights_ud2([1.0, 2.0], t)
            dl = [x[2 * (k % n) + (1 if d == 2 else 0)] * h ** d for k in (j - 1, j) for d in (0, 2)]
            dr = [x[2 * (k % n) + (1 if d == 2 else 0)] * h ** d for k in (j + 1, j + 2) for d in (0, 2)]
        out.append((float(wl @ dl - wr @ dr), float((bl * dwl @ dl - br * dwr @ dr) / h)))
    return out


def eliminated(form, g, A):
    """The operator u -> beta u'' at the nodes, from the solve's rows without the node equations, the pin and lambda."""
    n = g.n
    if form == "b":
        return A[:n, :n].copy()
    s = 3 if form == "a" else 2
    rows = A[: (s - 1) * n, : s * n]
    ucols = [s * k for k in range(n)]
    dcols = [c for c in range(s * n) if c % s]
    X = -np.linalg.solve(rows[:, dcols], rows[:, ucols])
    D2 = X[(s - 2)::(s - 1)]                        # u'' rows of the eliminated unknowns
    return g.beta[:, None] * D2
