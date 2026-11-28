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


def step(M, u, t, dt, name, vscale=1.0):
    V, P, T, F = M["V"] * vscale, M["P"], M["T"], M["F"]
    n = M["n"]
    I = np.eye(n)
    B = lambda c, q: np.einsum("ijk,j,k->i", T, c, q)
    be = lambda rhs, tau: np.linalg.solve(I - tau * V, rhs)
    u0 = u
    if name == "V2-S":
        u0 = sdirk_h(V, dt / 2) @ u                  # first viscous half step (state at t^n, no explicit V)
    aV = 0.0
    if name == "V2-I":
        aV = (be(u0, dt / 2) - u0) / (dt / 2)        # implicit viscous acceleration: V W, (1 - dt/2 V) W = u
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
    elif name in ("V2-I", "V2-I explicit"):
        a = (u1 - u0) / dt                           # SDIRK2 for u' = a + V u from u^n
        U1 = be(u0 + GAM * dt * a, GAM * dt)
        k1 = (U1 - u0) / (GAM * dt)                  # = a + V U1
        u2 = be(u0 + (1.0 - GAM) * dt * k1 + GAM * dt * a, GAM * dt)
    elif name == "d1+CN (explicit predictor)":
        u2 = be(u1 + 0.5 * dt * (V @ u0), dt / 2)
    return P @ (u2 - dt * gP)


NAMES = ("d1+BE", "d1+SDIRK2 drop-in", "V2-S", "V2-I", "V2-I explicit", "d1+CN (explicit predictor)")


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
            u, dt = u0.copy(), T / steps
            for k in range(steps):
                u = step(M, u, k * dt, dt, name, vscale)
            err.append(np.abs(u - ref).max())
        print("   %-28s %s  ratio %.2f" % (name, " ".join("%.2e" % e for e in err), err[-2] / err[-1]))


# --- 3. the stiff limit ------------------------------------------------------------------------------------------
def linear_step(M, dt, name, vscale):
    """The step as a matrix (B = 0, F = 0)."""
    M0 = dict(M, T=np.zeros_like(M["T"]), F=lambda t: 0.0)
    n = M["n"]
    return np.array([step(M0, e, 0.0, dt, name, vscale) for e in np.eye(n)]).T


def predictor_gain(M, dt, name, vscale):
    """Norm of the map u^n -> half-step state uh (B = 0, F = 0)."""
    V, P = M["V"] * vscale, M["P"]
    I = np.eye(M["n"])
    if name == "V2-S":
        A = sdirk_h(V, dt / 2)
    elif name == "V2-I":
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
        for name in ("d1+BE", "V2-S", "V2-I"):
            u, dt = u0.copy(), T / steps
            for k in range(steps):
                u = step(M, u, k * dt, dt, name, s)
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


if __name__ == "__main__":
    np.set_printoptions(linewidth=200)
    stability_functions()
    order_table()
    stiff_table()
    stiff_error()
    oscillator()
