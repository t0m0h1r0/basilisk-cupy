"""design/180: where the second-order terms of a conservative multi-dimensional transport come from.
No solver is run: (A) symbolic leading terms, (B) a 2-D periodic passive scalar carried by a prescribed steady
divergence-free velocity, finite volumes on cell averages.

  OMP_NUM_THREADS=1 python -u design/checks/180_flux_errors.py        (a few minutes)

(B) Velocity: uniform (1, 0.37), or the shear u = 1 + a sin(2 pi y), v = 0.37 (exact solution by characteristics).
The face-normal velocity is the exact face average. Variants:
  reconstruction : "lin" (centred slope, Fromm) / "par" (average-preserving parabola: third order)
  time           : "split" (x and y sweeps, order alternating, each sweep the exact swept-interval average of the
                   reconstruction = traced in time) / "mol" (unsplit fluxes at an instant + RK4 at a small CFL:
                   no splitting and no time error, the spatial truncation alone)
  product        : flux = <u> <Q>  or  <u> <Q> + (h^2/12) u_y dQ/dy  (the face average of a product)
"""
import numpy as np
import sympy as sp

A_SHEAR, V0 = 0.5, 0.37
GX = np.array([-np.sqrt(3 / 5), 0.0, np.sqrt(3 / 5)]) / 2.0
GW = np.array([5.0, 8.0, 5.0]) / 18.0


# --- A. symbolic ----------------------------------------------------------------------------------------------------
def symbolic():
    x, y, h, C = sp.symbols("x y h C", positive=True)
    q = sp.Function("q")
    print("A. leading local terms (h: cell size, C: Courant number of the sweep)")
    # 1 normal reconstruction of the swept-interval average from cell averages (constant speed, 1-D)
    xi = sp.symbols("xi")
    co = sp.symbols("q0:6")
    poly = sum(c * xi**k / sp.factorial(k) for k, c in enumerate(co))          # Taylor polynomial around the cell centre
    avg = lambda a, b: sp.integrate(poly, (xi, a, b)) / (b - a)
    qm, q0, qp = avg(-3 * h / 2, -h / 2), avg(-h / 2, h / 2), avg(h / 2, 3 * h / 2)
    exact = avg(h / 2 - C * h, h / 2)                                          # what leaves through the right face
    s, c2 = (qp - qm) / 2, (qp - 2 * q0 + qm) / 2
    lin = q0 + s * (1 - C) / 2
    par = q0 - c2 / 12 + s * (1 - C) / 2 + c2 * (sp.Rational(1, 8) - (sp.Rational(1, 2) - C) ** 3) / (3 * C)
    for name, rec in (("linear (Fromm)", lin), ("parabola", par)):
        err = sp.expand(sp.simplify(rec - exact))
        lead = [(k, sp.factor(err.coeff(co[k]))) for k in range(1, 6) if sp.simplify(err.coeff(co[k])) != 0][0]
        print("   1 swept average, %-15s error = %s * d^%d q/dx^%d" % (name, lead[1], lead[0], lead[0]))
    # 2 / 3 face average of a product against the product of face averages, and centre value against the average
    u = sp.Function("u")
    eta = sp.symbols("eta")
    ser = lambda f: sum(sp.diff(f(y), y, k) * eta**k / sp.factorial(k) for k in range(5))
    fa = lambda e: sp.integrate(e, (eta, -h / 2, h / 2)) / h
    prod = sp.expand(fa(sp.expand(ser(u) * ser(q))) - fa(ser(u)) * fa(ser(q)))
    print("   3 <u q> - <u><q> on a face  = %s + O(h^4)" % sp.simplify(sum(t for t in prod.as_ordered_terms() if sp.degree(t, h) == 2)))
    cen = sp.expand(fa(ser(q)) - q(y))
    print("   2 <q> - q(face centre)      = %s + O(h^4)" % sp.simplify(sum(t for t in cen.as_ordered_terms() if sp.degree(t, h) == 2)))
    # 4 splitting: commutator of the two one-dimensional transports, L_x = -d/dx(u .), L_y = -d/dy(v .)
    X, Y = sp.symbols("X Y")
    U, Vv, Q = sp.Function("u")(X, Y), sp.Function("v")(X, Y), sp.Function("q")(X, Y)
    Lx = lambda f: -sp.diff(U * f, X)
    Ly = lambda f: -sp.diff(Vv * f, Y)
    com = sp.expand(Lx(Ly(Q)) - Ly(Lx(Q)))
    shear = sp.simplify(com.subs({U: sp.Function("u")(Y), Vv: sp.Symbol("V")}).doit())
    print("   4 one step x then y, minus the exact step = (dt^2/2) [L_x, L_y] q;  for u(y), v = V:  [L_x, L_y] q = %s" % shear)
    print("     alternating the order cancels this term over two steps (the pair is symmetric): second order in time,")
    print("     i.e. O(C^2 h^2) at a fixed Courant number - not higher")
    # 5 midpoint rule in time for the flux
    t, dt = sp.symbols("t dt")
    Fl = sp.Function("F")
    tm = sum(sp.diff(Fl(t), t, k) * eta**k / sp.factorial(k) for k in range(5))
    mid = sp.expand(sp.integrate(tm, (eta, -dt / 2, dt / 2)) / dt - Fl(t))
    print("   5 time average of a flux - its midpoint value = %s + O(dt^4)" % sp.simplify(sum(tt for tt in mid.as_ordered_terms() if sp.degree(tt, dt) == 2)))
    # 6 the collocated projection: cell averages -> face (arithmetic mean), face gradient, face -> cell (mean of two faces)
    cav = lambda c: sp.integrate(poly, (xi, c - h / 2, c + h / 2)) / h      # cell average centred at c (face at xi = 0)
    pt = lambda e, kk: sp.expand(e).coeff(co[kk])
    interp = sp.expand((cav(-h / 2) + cav(h / 2)) / 2 - poly.subs(xi, 0))
    grad = sp.expand((cav(h / 2) - cav(-h / 2)) / h - sp.diff(poly, xi).subs(xi, 0))
    back = sp.expand((poly.subs(xi, -h / 2) + poly.subs(xi, h / 2)) / 2 - poly.subs(xi, 0))
    print("   6 mean of the two cell averages - face value   = %s * d2q" % sp.factor(pt(interp, 2)))
    print("     difference of the two cell averages / h - face derivative = %s * d3q" % sp.factor(pt(grad, 3)))
    print("     mean of the two face values - cell-centre value = %s * d2q" % sp.factor(pt(back, 2)))


# --- B. the scalar model ----------------------------------------------------------------------------------------------
def q0(x, y):
    return np.sin(2 * np.pi * x) * np.cos(4 * np.pi * y) + 0.5 * np.cos(2 * np.pi * (x + y))


def cell_average(f, n):
    h = 1.0 / n
    c = (np.arange(n) + 0.5) * h
    out = np.zeros((n, n))
    for a, wa in zip(GX, GW):
        for b, wb in zip(GX, GW):
            X, Y = np.meshgrid(c + a * h, c + b * h, indexing="ij")
            out += wa * wb * f(X, Y)
    return out


def exact(n, T, a):
    def f(X, Y):
        y0 = Y - V0 * T
        x0 = X - T - (a * (np.cos(2 * np.pi * y0) - np.cos(2 * np.pi * Y)) / (2 * np.pi * V0) if a else 0.0)
        return q0(x0, y0)
    return cell_average(f, n)


def recon(q, ax, C, kind):
    """Swept-interval average through the upper face of each cell along ax (velocity > 0); C = 0: the face value."""
    qp, qm = np.roll(q, -1, ax), np.roll(q, 1, ax)
    s = (qp - qm) / 2.0
    if kind == "lin":
        return q + s * (1.0 - C) / 2.0
    c2 = (qp - 2.0 * q + qm) / 2.0
    w = np.where(C > 1e-12, (0.125 - (0.5 - C) ** 3) / (3.0 * np.maximum(C, 1e-12)), 0.25)
    return q - c2 / 12.0 + s * (1.0 - C) / 2.0 + c2 * w


def run(n, a, cfl, kind, time, product, T=0.5):
    h = 1.0 / n
    yc = (np.arange(n) + 0.5) * h
    # exact face averages of u over the x-faces of row j, and du/dy there
    ubar = 1.0 + a * (np.cos(2 * np.pi * (yc - h / 2)) - np.cos(2 * np.pi * (yc + h / 2))) / (2 * np.pi * h)
    uy = a * (np.sin(2 * np.pi * (yc + h / 2)) - np.sin(2 * np.pi * (yc - h / 2))) / h
    q = cell_average(q0, n)
    umax = 1.0 + abs(a)
    steps = int(np.ceil(T * umax / (cfl * h)))
    dt = T / steps

    def flux_x(q, tau):
        C = ubar[None, :] * tau / h
        Q = recon(q, 0, C * np.ones_like(q), kind)
        F = ubar[None, :] * Q
        if product:
            F = F + h * h / 12.0 * uy[None, :] * (np.roll(Q, -1, 1) - np.roll(Q, 1, 1)) / (2.0 * h)
        return F

    def flux_y(q, tau):
        return V0 * recon(q, 1, V0 * tau / h * np.ones_like(q), kind)

    if time == "split":
        for k in range(steps):
            for ax in ((0, 1) if k % 2 == 0 else (1, 0)):
                F = flux_x(q, dt) if ax == 0 else flux_y(q, dt)
                q = q - dt / h * (F - np.roll(F, 1, ax))
    else:                                                       # method of lines, RK4
        def rhs(q):
            Fx, Fy = flux_x(q, 0.0), flux_y(q, 0.0)
            return -(Fx - np.roll(Fx, 1, 0)) / h - (Fy - np.roll(Fy, 1, 1)) / h
        for _ in range(steps):
            k1 = rhs(q)
            k2 = rhs(q + 0.5 * dt * k1)
            k3 = rhs(q + 0.5 * dt * k2)
            k4 = rhs(q + dt * k3)
            q = q + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
    e = q - exact(n, T, a)
    return float(np.sqrt((e * e).mean()))


def table():
    global V0
    grids = (64, 128, 256, 512)
    print("B. passive scalar, L2 error at T = 0.5 for N = %s and the ratios" % " / ".join(str(n) for n in grids))

    def show(name, **kw):
        e = [run(n, **kw) for n in grids]
        print("   %-52s %s  ratios %s" % (name, " / ".join("%.2e" % v for v in e),
                                         " ".join("%.2f" % (e[i] / e[i + 1]) for i in range(len(e) - 1))))
        return e

    show("uniform velocity, split, linear, CFL 0.5", a=0.0, cfl=0.5, kind="lin", time="split", product=False)
    show("uniform velocity, split, parabola, CFL 0.5", a=0.0, cfl=0.5, kind="par", time="split", product=False)
    show("shear, split, linear, CFL 0.5", a=A_SHEAR, cfl=0.5, kind="lin", time="split", product=False)
    e1 = show("shear, split, parabola, CFL 0.5", a=A_SHEAR, cfl=0.5, kind="par", time="split", product=False)
    show("shear, split, parabola, CFL 0.125", a=A_SHEAR, cfl=0.125, kind="par", time="split", product=False)
    e2 = show("shear, split, parabola + product, CFL 0.5", a=A_SHEAR, cfl=0.5, kind="par", time="split", product=True)
    show("shear, split, parabola + product, CFL 0.125", a=A_SHEAR, cfl=0.125, kind="par", time="split", product=True)
    show("shear, unsplit RK4 (CFL 0.2), parabola", a=A_SHEAR, cfl=0.2, kind="par", time="mol", product=False)
    show("shear, unsplit RK4 (CFL 0.2), parabola + product", a=A_SHEAR, cfl=0.2, kind="par", time="mol", product=True)
    keep = V0
    V0 = 1e-3                                                   # transport in x only: no second sweep, no splitting
    e3 = show("x only (v = 1e-3): split, parabola, CFL 0.5", a=A_SHEAR, cfl=0.5, kind="par", time="split", product=False)
    e4 = show("x only (v = 1e-3): split, parabola + product", a=A_SHEAR, cfl=0.5, kind="par", time="split", product=True)
    V0 = keep
    assert e1[2] / e1[3] < 4.5 and e2[2] / e2[3] > 7.0          # without the product term: second order in the end
    assert e3[2] / e3[3] < 4.2 and e4[2] / e4[3] > 7.5


if __name__ == "__main__":
    symbolic()
    table()
