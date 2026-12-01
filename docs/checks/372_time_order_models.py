"""#372 (audit, docs/notes/157): small models for the time order. Run: PYTHONPATH=. python docs/checks/372_time_order_models.py
(1) kink / value jump of the right-hand side, and SDIRK2 coefficients frozen at the step end (numpy only);
(2) single phase on the V-2 prototype (prototypes/mac_v2): order-2 transport, predictor rate multiplied by lam."""
import numpy as np
g = 1 - 1 / np.sqrt(2)

def rk2(F, y, t, dt):                       # explicit midpoint
    return y + dt * F(y + 0.5 * dt * F(y, t), t + 0.5 * dt)

def rk4(F, y, t, dt):
    k1 = F(y, t); k2 = F(y + dt / 2 * k1, t + dt / 2); k3 = F(y + dt / 2 * k2, t + dt / 2); k4 = F(y + dt * k3, t + dt)
    return y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def solve(step, F, y0, T, n):
    y, dt = y0, T / n
    for i in range(n):
        y = step(F, y, i * dt, dt)
    return y

def table(name, step, F, exact, T=2.0, ns=(40, 80, 160, 320, 640, 1280), shifts=64):
    """mean over shifted start values (the event's position inside a step is random)."""
    errs = []
    for n in ns:
        e = [abs(solve(step, F, s, T, n) - exact(s, T)) for s in np.linspace(0.0, 0.3, shifts)]
        errs.append(np.sqrt(np.mean(np.square(e))))
    print(f"{name:34s}", " ".join("%.2f" % np.log2(a / b) for a, b in zip(errs, errs[1:])))

# kink: y' = 1 + max(y - 1, 0)       (continuous, derivative jumps at y = 1)
Fk = lambda y, t: 1.0 + max(y - 1.0, 0.0)
def exk(s, T):
    t1 = 1.0 - s
    return s + T if T <= t1 else 1.0 + (np.exp(T - t1) - 1.0)
# jump: y' = 1 (y < 1), 2 (y >= 1)
Fj = lambda y, t: 1.0 if y < 1.0 else 2.0
def exj(s, T):
    t1 = 1.0 - s
    return s + T if T <= t1 else 1.0 + 2.0 * (T - t1)
for nm, st in (("midpoint RK2", rk2), ("RK4", rk4)):
    table(f"kink  {nm}", st, Fk, exk)
    table(f"jump  {nm}", st, Fj, exj)

# SDIRK2 for y' = -k(t) y with k(t) = 1 + sin t: stage coefficients at the stage times / both at the step end
k = lambda t: 1.0 + np.sin(t)
ex = lambda T: np.exp(-(T + 1 - np.cos(T)))
def sdirk(y, t, dt, t1, t2):
    k1 = -k(t1) * y / (1 + g * dt * k(t1)); Y2 = y + (1 - g) * dt * k1
    return Y2 / (1 + g * dt * k(t2))
for nm, tm in (("coeff at stage times", lambda t, dt: (t + g * dt, t + dt)),
               ("coeff at step end (S1's C1/C2)", lambda t, dt: (t + dt, t + dt)),
               ("coeff at midpoint", lambda t, dt: (t + dt / 2, t + dt / 2))):
    e = []
    for n in (40, 80, 160, 320, 640):
        dt = 2.0 / n; y = 1.0
        for i in range(n):
            y = sdirk(y, i * dt, dt, *tm(i * dt, dt))
        e.append(abs(y - ex(2.0)))
    print(f"SDIRK2 {nm:34s}", " ".join("%.2f" % np.log2(a / b) for a, b in zip(e, e[1:])))


# --- (2) the predictor-transport consistency ----------------------------------------------------------------
from prototypes.mac_v2.tp import TwoPhaseGrid, StageSolver, GAMMA
from prototypes.mac_v2.transport import advect_rate
N = 32; h = 1.0 / N; nu = 0.01; T = 0.25

def run(lam, nstep):
    g = TwoPhaseGrid(N, "periodic", rho=(1.0, 1.0), mu=(nu, nu)); S = StageSolver(g, 1e-12)
    i = np.arange(N) * h; c = (np.arange(N) + 0.5) * h; f = np.zeros((N, N)); dt = T / nstep
    u = np.sin(2 * np.pi * i)[:, None] * np.cos(2 * np.pi * c)[None, :] + 0.5
    v = -np.cos(2 * np.pi * c)[:, None] * np.sin(2 * np.pi * i)[None, :] + 0.3
    kw = dict(uref=1.0)
    for _ in range(nstep):
        a, b = advect_rate(g, f, u, v)
        Uh, Vh, _ = S.solve(u + 0.5 * dt * lam * a, v + 0.5 * dt * lam * b, f, 0.5 * dt, None, None, **kw)
        au, av = advect_rate(g, f, Uh, Vh)
        gd = GAMMA * dt
        U1, V1, _ = S.solve(u + gd * au, v + gd * av, f, gd, None, None, **kw)
        k1u, k1v = (U1 - u) / gd, (V1 - v) / gd
        u, v, _ = S.solve(u + (1 - GAMMA) * dt * k1u + gd * au, v + (1 - GAMMA) * dt * k1v + gd * av, f, gd, None, None, **kw)
    return u, v

for lam in (1.0, 1.1, 0.5, 0.0):
    sols = [run(lam, n) for n in (16, 32, 64, 128, 256, 512)]
    d = [max(np.abs(a[0] - b[0]).max(), np.abs(a[1] - b[1]).max()) for a, b in zip(sols, sols[1:])]
    print("lam", lam, "diffs", ["%.2e" % x for x in d], "orders", ["%.2f" % np.log2(a / b) for a, b in zip(d, d[1:])], flush=True)
