"""design/214: second order in time for the viscous step. Small checks only (sympy / numpy / scipy; no solver).

  python design/checks/214_viscous_time.py

1. Stability functions of the candidate implicit formulae; no one-solve one-step formula is both second order and
   L-stable (algebra).
2. A small nonlinear matrix model of one fractional step (bilinear advection B, viscous operator V = D^-1 L with a
   density ratio 1000, a D-weighted projector P that does not commute with V): the global order of
   d1 + backward Euler, d1 + SDIRK2 as a drop-in, V2-S (Strang) and V2-I (implicit viscous acceleration in the
   predictor + SDIRK2 with the advective increment as a constant source).
3. The same model in the stiff limit (V scaled up): spectral radius and norm of the linear step, the gain from the
   start-of-step state to the predicted (half-step) state, and the error against the stiffness.
4. A damped oscillator: what backward Euler damping does to the decay rate and the frequency.
5. Forced steady states (the review of db9420c): the mode-wise steady value of V2-S, and a 1-D channel with walls at
   a fixed CFL (forced diffusion, and forced advection-diffusion with a through-flow).
6. Forced steady state with a projection that does not commute with V (issue #233): which pressure gradient the
   viscous step is given decides whether the steady state depends on dt.
"""
import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.linalg import expm

GAM = 1.0 - 1.0 / np.sqrt(2.0)


# --- 1. stability functions --------------------------------------------------------------------------------------
def stability_functions():
    z = sp.symbols("z")
    g = 1 - 1 / sp.sqrt(2)
    out = {
        "backward Euler": (1 / (1 - z), 1, "no"),
        "Crank-Nicolson": ((1 + z / 2) / (1 - z / 2), 1, "L u^n"),
        "SDIRK2 (gamma = 1 - 1/sqrt 2)": ((1 + (1 - 2 * g) * z) / (1 - g * z) ** 2, 2, "no"),
        "extrapolated backward Euler": (2 / (1 - z / 2) ** 2 - 1 / (1 - z), 3, "no"),
    }
    # TR-BDF2 with gamma = 2 - sqrt 2: trapezoid to t + gamma dt, then BDF2.
    c = 2 - sp.sqrt(2)
    u1 = (1 + c * z / 2) / (1 - c * z / 2)
    u2 = (u1 / (c * (2 - c)) - (1 - c) ** 2 / (c * (2 - c))) / (1 - (1 - c) / (2 - c) * z)
    out["TR-BDF2 (gamma = 2 - sqrt 2)"] = (sp.simplify(u2), 2, "L u^n")
    print("1. stability functions: order, error constant (coefficient of z^3 minus 1/6), R(-inf), solves, explicit L")
    for name, (R, solves, expl) in out.items():
        ser = sp.series(R - sp.exp(z), z, 0, 4).removeO()
        order = min(k for k in range(1, 4) if sp.simplify(ser.coeff(z, k)) != 0) - 1
        c3 = sp.N(sp.simplify(sp.series(R, z, 0, 4).removeO().coeff(z, 3) - sp.Rational(1, 6)), 4)
        print("   %-32s order %d, c3 %+.4f, R(-inf) %+.3f, solves %d, explicit %s"
              % (name, order, c3, float(sp.limit(R, z, -sp.oo)), solves, expl))
    same = sp.simplify(out["TR-BDF2 (gamma = 2 - sqrt 2)"][0] - out["SDIRK2 (gamma = 1 - 1/sqrt 2)"][0])
    print("   TR-BDF2 and SDIRK2 have the same stability function:", same == 0)
    # one solve, one step: R = (1 + b z) / (1 - a z). Second order forces a = 1/2, b = 1/2, hence R(-inf) = -1.
    a, b = sp.symbols("a b")
    R = (1 + b * z) / (1 - a * z)
    ser = sp.series(R - sp.exp(z), z, 0, 3).removeO()
    sol = sp.solve([ser.coeff(z, 1), ser.coeff(z, 2)], [a, b], dict=True)
    print("   one solve per step, (1 + b z)/(1 - a z): second order only for", sol,
          "-> R(-inf) =", [sp.limit(R.subs(s), z, -sp.oo) for s in sol])
    # BDF2 (history): (3/2 - z) x^2 - 2 x + 1/2 = 0. Both roots go to 0 as z -> -inf.
    x = sp.symbols("x")
    roots = sp.solve((sp.Rational(3, 2) - z) * x**2 - 2 * x + sp.Rational(1, 2), x)
    print("   BDF2 (one solve, uses u^{n-1}): roots at z -> -inf:", [sp.limit(r, z, -sp.oo) for r in roots],
          "; variable steps are zero-stable below a step ratio 1 + sqrt 2 (known result, not derived here)")


# --- 2. the matrix model ----------------------------------------------------------------------------------------
def model(n=12, m=5, ratio=1000.0, seed=3, adv=1.0):
    rng = np.random.default_rng(seed)
    rho = np.where(rng.random(n) < 0.5, 1.0, 1.0 / ratio)
    K = rng.standard_normal((2 * n, n))
    K -= K.mean(axis=1, keepdims=True)               # rows sum to zero: a uniform state has no viscous force
    mu = np.where(rng.random(2 * n) < 0.5, 1.0, 1.0 / 55.0)
    L = -K.T @ (mu[:, None] * K) / n
    V = L / rho[:, None]                             # (1/rho) L: stiff where rho is small
    G = rng.standard_normal((n, m))
    Dinv = np.diag(1.0 / rho)
    P = np.eye(n) - Dinv @ G @ np.linalg.solve(G.T @ Dinv @ G, G.T)   # D-weighted projection on {G^T u = 0}
    T = adv * rng.standard_normal((n, n, n)) / n     # B(c, q)_i = T_ijk c_j q_k
    f0, f1 = rng.standard_normal(n), rng.standard_normal(n)
    return dict(n=n, V=V, P=P, T=T, F=lambda t: f0 * np.cos(3.0 * t) + f1 * np.sin(2.0 * t), rho=rho)


def sdirk_h(V, tau):
    """Homogeneous SDIRK2 as a matrix: two backward Euler solves with gamma tau, no explicit V."""
    n = len(V)
    S = np.linalg.inv(np.eye(n) - GAM * tau * V)
    return S @ (np.eye(n) + (1.0 - GAM) / GAM * (S - np.eye(n)))


def step(M, u, t, dt, name, vscale=1.0, aux=None):
    """One step. For "V2-I lag" the pair (u, aux) is the state: aux is the viscous acceleration V U2 of the last
    stage of the previous step's solve (None on the first step: the half-step solve of V2-I is used instead)."""
    V, P, T, F = M["V"] * vscale, M["P"], M["T"], M["F"]
    n = M["n"]
    I = np.eye(n)
    B = lambda c, q: np.einsum("ijk,j,k->i", T, c, q)
    be = lambda rhs, tau: np.linalg.solve(I - tau * V, rhs)
    u0 = u
    if name == "V2-S":
        u0 = sdirk_h(V, dt / 2) @ u                  # first viscous half step (state at t^n, no explicit V)
    aV = 0.0
    if name == "V2-I" or (name == "V2-I lag" and aux is None):
        aV = (be(u0, dt / 2) - u0) / (dt / 2)        # implicit viscous acceleration: V W, (1 - dt/2 V) W = u
    elif name == "V2-I lag":
        aV = aux                                     # V U2 of the previous step's last stage (no extra solve)
    elif name in ("V2-I explicit", "d1+CN (explicit predictor)"):
        aV = V @ u0
    ut = u0 + 0.5 * dt * (B(u0, u0) + F(t) + aV)     # predictor
    uh = P @ ut                                      # half projection
    gP = (uh - ut) / (0.5 * dt)
    us = u0 + dt * (B(uh, uh) + F(t + 0.5 * dt))     # transport with the half-step state
    u1 = us + dt * gP
    if name == "d1+BE":
        u2 = be(u1, dt)
    elif name == "d1+SDIRK2 drop-in":
        u2 = sdirk_h(V, dt) @ u1
    elif name == "V2-S":
        u2 = sdirk_h(V, dt / 2) @ u1
    elif name in ("V2-I", "V2-I explicit", "V2-I lag"):
        a = (u1 - u0) / dt                           # SDIRK2 for u' = a + V u from u^n
        U1 = be(u0 + GAM * dt * a, GAM * dt)
        k1 = (U1 - u0) / (GAM * dt)                  # = a + V U1
        rhs2 = u0 + (1.0 - GAM) * dt * k1 + GAM * dt * a
        u2 = be(rhs2, GAM * dt)
        if name == "V2-I lag":
            return P @ (u2 - dt * gP), (u2 - rhs2) / (GAM * dt)      # = V U2, read from the solve
    elif name == "d1+CN (explicit predictor)":
        u2 = be(u1 + 0.5 * dt * (V @ u0), dt / 2)
    return P @ (u2 - dt * gP)


NAMES = ("d1+BE", "d1+SDIRK2 drop-in", "V2-S", "V2-I", "V2-I lag", "V2-I explicit", "d1+CN (explicit predictor)")


def advance(M, u, t, dt, name, vscale, aux):
    out = step(M, u, t, dt, name, vscale, aux)
    return out if isinstance(out, tuple) else (out, None)


def reference(M, u0, T, vscale=1.0):
    V, P, Tn, F = M["V"] * vscale, M["P"], M["T"], M["F"]
    rhs = lambda t, u: P @ (np.einsum("ijk,j,k->i", Tn, u, u) + V @ u + F(t))
    return solve_ivp(rhs, (0.0, T), u0, method="Radau", rtol=1e-11, atol=1e-13).y[:, -1]


def order_table(vscale=0.02, T=1.0):
    M = model()
    u0 = M["P"] @ np.random.default_rng(1).standard_normal(M["n"])
    ref = reference(M, u0, T, vscale)
    lam = np.abs(np.linalg.eigvals(M["V"] * vscale)).max()
    print("2. global error at T = 1 (max |lambda| of V = %.3g), steps 40 / 80 / 160 / 320, last ratio" % lam)
    for name in NAMES:
        err = []
        for steps in (40, 80, 160, 320):
            u, dt, aux = u0.copy(), T / steps, None
            for k in range(steps):
                u, aux = advance(M, u, k * dt, dt, name, vscale, aux)
            err.append(np.abs(u - ref).max())
        print("   %-28s %s  ratio %.2f" % (name, " ".join("%.2e" % e for e in err), err[-2] / err[-1]))


# --- 3. the stiff limit ------------------------------------------------------------------------------------------
def linear_step(M, dt, name, vscale):
    """The step as a matrix (B = 0, F = 0). For "V2-I lag" the state is (u, aux): a 2n x 2n matrix."""
    M0 = dict(M, T=np.zeros_like(M["T"]), F=lambda t: 0.0)
    n = M["n"]
    if name == "V2-I lag":
        cols = []
        for e in np.eye(2 * n):
            u, aux = step(M0, e[:n], 0.0, dt, name, vscale, e[n:] / dt)      # aux scaled by dt: same units as u
            cols.append(np.concatenate([u, aux * dt]))
        return np.array(cols).T
    return np.array([step(M0, e, 0.0, dt, name, vscale) for e in np.eye(n)]).T


def predictor_gain(M, dt, name, vscale):
    """Norm of the map u^n -> half-step state uh (B = 0, F = 0)."""
    V, P = M["V"] * vscale, M["P"]
    I = np.eye(M["n"])
    if name == "V2-S":
        A = sdirk_h(V, dt / 2)
    elif name in ("V2-I", "V2-I lag"):               # for the lag form: the first step's value (later: bounded by the solve)
        A = I + (np.linalg.inv(I - 0.5 * dt * V) - I)
    elif name in ("V2-I explicit", "d1+CN (explicit predictor)"):
        A = I + 0.5 * dt * V
    else:
        A = I
    return np.linalg.norm(P @ A, 2)


def stiff_table(dt=0.01):
    M = model()
    lam0 = np.abs(np.linalg.eigvals(M["V"])).max()
    norm_P = np.linalg.norm(M["P"], 2)
    print("3. stiff limit, dt = %g: spectral radius / 2-norm of the linear step (relative to |P| = %.3g) / "
          "gain to the half-step state (relative to |P|)" % (dt, norm_P))
    scales = (1e-3, 1e-1, 1e1, 1e3)
    print("   max |lambda| dt:              " + "   ".join("%-22.3g" % (lam0 * s * dt) for s in scales))
    for name in NAMES:
        row = []
        for s in scales:
            S = linear_step(M, dt, name, s)
            row.append("%.3f / %.3g / %.3g" % (np.abs(np.linalg.eigvals(S)).max(), np.linalg.norm(S, 2) / norm_P,
                                               predictor_gain(M, dt, name, s) / norm_P))
        print("   %-28s %s" % (name, "   ".join("%-22s" % r for r in row)))


def stiff_error(T=1.0, steps=100):
    """Error at fixed dt against the size of the viscous operator: where backward Euler's first-order term saturates."""
    M = model()
    u0 = M["P"] @ np.random.default_rng(1).standard_normal(M["n"])
    print("   error at T = 1, %d steps, against the scale of V (max |lambda| dt in brackets)" % steps)
    for s in (0.002, 0.02, 0.2, 2.0):
        ref = reference(M, u0, T, s)
        lam = np.abs(np.linalg.eigvals(M["V"] * s)).max() * T / steps
        row = []
        for name in ("d1+BE", "V2-S", "V2-I", "V2-I lag"):
            u, dt, aux = u0.copy(), T / steps, None
            for k in range(steps):
                u, aux = advance(M, u, k * dt, dt, name, s, aux)
            row.append("%s %.2e" % (name, np.abs(u - ref).max()))
        print("   scale %-6g [%-8.3g]  %s   (|u| %.2g)" % (s, lam, "   ".join(row), np.abs(ref).max()))


# --- 4. damped oscillator -------------------------------------------------------------------------------------------
def oscillator():
    """x' = v, v' = -w^2 x - 2 g v. Velocity-Verlet pairing for the spring (d1 type); the damping by backward Euler
    or by SDIRK2 on the velocity. Relative errors of the decay rate and of the frequency."""
    print("4. damped oscillator (w = 1): relative error of the decay rate / of the frequency")
    w = 1.0
    for gdamp in (0.02, 0.1):
        for dt in (0.2, 0.1, 0.05):
            row = []
            for name in ("BE", "SDIRK2 (Strang)"):
                def one(y):
                    x, v = y
                    if name != "BE":
                        v = v * float(sdirk_h(np.array([[-2 * gdamp]]), dt / 2)[0, 0])
                    vh = v - 0.5 * dt * w * w * x
                    x = x + dt * vh
                    v = vh - 0.5 * dt * w * w * x
                    if name == "BE":
                        v = v / (1 + 2 * gdamp * dt)
                    else:
                        v = v * float(sdirk_h(np.array([[-2 * gdamp]]), dt / 2)[0, 0])
                    return np.array([x, v])
                S = np.array([one(e) for e in np.eye(2)]).T
                ev = np.linalg.eigvals(S)[0]
                rate, freq = -np.log(abs(ev)) / dt, abs(np.angle(ev)) / dt
                row.append("%s %+.2e / %+.2e" % (name, rate / gdamp - 1, freq / np.sqrt(w * w - gdamp**2) - 1))
            print("   g = %-5g dt = %-5g  %s   (-g dt = %+.1e)" % (gdamp, dt, "   ".join(row), -gdamp * dt))


# --- 5. steady states under forcing (the review of db9420c: V2-S) ---------------------------------------------------
def sdirk_R(z):
    return (1.0 + (1.0 - 2.0 * GAM) * z) / (1.0 - GAM * z) ** 2


def steady_ratio():
    """u' = -lam u + f. V2-S: u <- S (S u + dt f), S = R(-z/2), z = lam dt: steady value / exact = z S / (1 - S^2).
    Backward Euler (u <- (u + dt f) / (1 + z)) and V2-I (SDIRK2 with the constant source f) are exact."""
    print("5. forced steady state of one mode, steady value / exact (z = lambda dt)")
    zs = (0.1, 1.0, 3.0, 4.83, 10.0, 100.0)
    S = [sdirk_R(-z / 2.0) for z in zs]
    print("   z:        " + "  ".join("%-8g" % z for z in zs))
    print("   V2-S:     " + "  ".join("%-8.3f" % (z * s / (1.0 - s * s)) for z, s in zip(zs, S)))
    print("   BE, V2-I: " + "  ".join("%-8.3f" % 1.0 for z in zs) + "  (exact: the fixed point is lam u = f)")
    print("   implicit predictor acceleration of V2-I, a_V / (V u) = 1 / (1 + z/2): "
          + "  ".join("%.3f" % (1.0 / (1.0 + z / 2.0)) for z in zs))


def channel(n, name, nu, c=0.0, C=0.5, U=1.0):
    """1-D model with walls, to the steady state: u_t + c u_x = nu u_xx + 1, u(0) = u(1) = 0. dt = C h / U (fixed CFL
    with a reference speed U, also when c = 0: plain forced diffusion = the Poiseuille profile). Transport: the
    upwind face value u_i + (1 - C_c)/2 slope + (dt/2) s (s = the predictor's source: 1, plus the viscous acceleration
    when the scheme has one); diffusion: second-order differences, ghost = -u. Returns max |u - exact| / max exact
    of the step's steady state, and the spectral radius of the step (N <= 128)."""
    from scipy.linalg import solve_banded
    h = 1.0 / n
    dt = C * h / U
    x = (np.arange(n) + 0.5) * h
    if c == 0.0:
        exact = x * (1.0 - x) / (2.0 * nu)
    else:
        exact = (x - np.expm1(c * x / nu) / np.expm1(c / nu)) / c
    main = -2.0 * np.ones(n)
    main[0] = main[-1] = -3.0                                   # wall: ghost = -u

    def D(v):
        out = main * v
        out[1:] += v[:-1]
        out[:-1] += v[1:]
        return nu * out / h**2

    def be(rhs, tau):
        ab = np.zeros((3, n))
        ab[0, 1:] = -tau * nu / h**2
        ab[2, :-1] = -tau * nu / h**2
        ab[1] = 1.0 - tau * nu * main / h**2
        return solve_banded((1, 1), ab, rhs)

    def sdirk(v, tau, a=0.0):                                   # u' = a + D u over tau, from v; returns (U2, D U2)
        U1 = be(v + GAM * tau * a, GAM * tau)
        k1 = (U1 - v) / (GAM * tau)
        rhs2 = v + (1.0 - GAM) * tau * k1 + GAM * tau * a
        U2 = be(rhs2, GAM * tau)
        return U2, (U2 - rhs2) / (GAM * tau)                    # the second value is D U2, read from the solve

    def transport(v, src):
        cc = c * dt / h
        vg = np.concatenate([[-v[0]], v, [-v[-1]]])
        slope = (vg[2:] - vg[:-2]) / 2.0
        uf = np.concatenate([[0.0], v + (1.0 - cc) / 2.0 * slope + 0.5 * dt * src])     # faces 0 .. n (inflow: wall)
        return -c * (uf[1:] - uf[:-1]) / h

    lag = name == "V2-I lag"

    def one(state):                                             # the step as a map of the state (u, or (u, aux) for lag)
        u = state[:n]
        u0 = sdirk(u, dt / 2)[0] if name == "V2-S" else u
        if name == "V2-I":
            aV = (be(u0, dt / 2) - u0) / (dt / 2)
        elif lag:
            aV = state[n:]
        else:
            aV = 0.0
        a = transport(u0, 1.0 + aV) + 1.0
        if name == "BE":
            return be(u0 + dt * a, dt)
        if name == "V2-S":
            return sdirk(u0 + dt * a, dt / 2)[0]
        new, aux = sdirk(u0, dt, a)
        return np.concatenate([new, aux]) if lag else new

    # the step is affine: state' = M state + b. The steady state solves (I - M) x = b; rho(M) tells whether it is reached
    m = 2 * n if lag else n
    b = one(np.zeros(m))
    M = np.array([one(e) - b for e in np.eye(m)]).T
    x = np.linalg.solve(np.eye(m) - M, b)
    radius = float(np.abs(np.linalg.eigvals(M)).max()) if n <= 128 else float("nan")
    return float(np.abs(x[:n] - exact).max() / exact.max()), radius


def channel_table():
    print("   1-D channel with walls, fixed CFL 0.5 (dt = 0.5 h): the steady state of the step (solved directly),")
    print("   max error / max exact for N = 32 .. 512, the last ratio, and the spectral radius of the step at N = 128")
    for nu, c in ((0.18, 0.0), (0.01, 0.0), (0.18, 1.0), (0.05, 1.0)):
        print("   nu = %g, c = %g%s" % (nu, c, "  (forced diffusion: the Poiseuille profile)" if c == 0.0 else
                                     "  (through-flow: a non-parallel balance)"))
        for name in ("BE", "V2-S", "V2-I", "V2-I lag"):
            r = [channel(n, name, nu, c) for n in (32, 64, 128, 256, 512)]
            e = [v[0] for v in r]
            print("      %-9s %s   ratio %.2f   radius %.4f" % (name, " ".join("%.2e" % v for v in e), e[-2] / e[-1], r[2][1]))
    print("   fixed N = 128, nu = 0.18, c = 1, dt halved (CFL 0.5 / 0.25 / 0.125 / 0.0625): the time error alone")
    for name in ("BE", "V2-S", "V2-I"):
        ref = channel(128, name, 0.18, 1.0, C=0.5 / 64)[0]
        e = [abs(channel(128, name, 0.18, 1.0, C=C)[0] - ref) for C in (0.5, 0.25, 0.125, 0.0625)]
        print("      %-9s %s   (difference of the error norm from CFL 1/128)" % (name, " ".join("%.2e" % v for v in e)))


# --- 6. forced steady state with a projection (issue #233) ----------------------------------------------------------
def steady_projection(scales=(0.02, 0.2, 2.0), dts=(0.04, 0.02, 0.01)):
    """Linear model (no advection): u' = P (V u + F), F steady, V = D^-1 L and the D-weighted projector P do not
    commute (in a periodic single-phase flow they do; with walls or a density jump they do not). Exact steady state:
    V u + F + D^-1 G phi = 0, G^T u = 0. The fixed point of one step of each scheme, solved directly:
      c (incremental)  : viscous step on u* + dt g with the STORED pressure gradient g of the last projection
      d1 + BE          : viscous step on u* + dt g_P, g_P = the half-step projection's pressure gradient (it answers
                         the predictor, which has no viscous force)
      V2-I             : the same with the implicit viscous acceleration in the predictor and SDIRK2
    Printed: max |u - exact| / max |exact|."""
    M = model()
    n, P0 = M["n"], M["P"]
    rng = np.random.default_rng(7)
    F0 = rng.standard_normal(n)
    I = np.eye(n)
    print("6. forced steady state with a projection that does not commute with V (issue #233): max error / max |u|")
    for sc in scales:
        V = M["V"] * sc
        # exact: u in range(P), (V u + F) in range(1 - P)  <=>  P (V u + F) = 0 and (1 - P) u = 0
        A = np.vstack([P0 @ V, I - P0])
        rhs = np.concatenate([-P0 @ F0, np.zeros(n)])
        ue = np.linalg.lstsq(A, rhs, rcond=None)[0]
        Ms = dict(M, V=M["V"], T=np.zeros_like(M["T"]), F=lambda t: F0)
        lam = np.abs(np.linalg.eigvals(V)).max()
        for dt in dts:
            row = []
            # c (incremental): state (u, g)
            def cstep(x):
                u, g = x[:n], x[n:]
                us = u + dt * F0
                u2 = np.linalg.solve(I - dt * V, us + dt * g)
                u3 = u2 - dt * g
                un = P0 @ u3
                return np.concatenate([un, (un - u3) / dt])
            b0 = cstep(np.zeros(2 * n))
            Mc = np.array([cstep(e) - b0 for e in np.eye(2 * n)]).T
            xc = np.linalg.lstsq(np.eye(2 * n) - Mc, b0, rcond=None)[0]
            row.append("c (incremental) %.1e" % (np.abs(xc[:n] - ue).max() / np.abs(ue).max()))
            for name in ("d1+BE", "V2-I"):
                f = lambda u: step(Ms, u, 0.0, dt, name, sc)
                b1 = f(np.zeros(n))
                M1 = np.array([f(e) - b1 for e in np.eye(n)]).T
                x = np.linalg.lstsq(np.eye(n) - M1, b1, rcond=None)[0]
                row.append("%s %.1e" % (name, np.abs(x - ue).max() / np.abs(ue).max()))
            print("   max |lambda| dt = %-7.3g  %s" % (lam * dt, "   ".join(row)))
    # the size of the term: d = g - g_P = -(1 - P) V u at the steady state (the viscous pressure)
    V = M["V"] * 0.2
    A = np.vstack([P0 @ V, I - P0])
    ue = np.linalg.lstsq(A, np.concatenate([-P0 @ F0, np.zeros(n)]), rcond=None)[0]
    d = -(I - P0) @ (V @ ue)
    print("   the viscous pressure gradient (1 - P) V u is %.2f of |V u| in this model (0 when V and P commute)"
          % (np.abs(d).max() / np.abs(V @ ue).max()))


if __name__ == "__main__":
    np.set_printoptions(linewidth=200)
    stability_functions()
    order_table()
    stiff_table()
    stiff_error()
    oscillator()
    steady_ratio()
    channel_table()
    steady_projection()
