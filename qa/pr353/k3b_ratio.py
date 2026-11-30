"""E: does the share of the dt term at the same eps grow with SSPRK(3,2) + eps Euler x2 (design/319 11.11) compared
with Heun + eps Euler (11.6)?  1-D periodic forced Burgers, Fromm in flux form + central viscosity.  phi3 as 11.2."""
import numpy as np
N = 64; h = 1 / N; x = np.arange(N) * h; NU = 0.005; T = 0.5

def L(u, t):
    um, up, upp = np.roll(u, 1), np.roll(u, -1), np.roll(u, -2)
    a = 0.5 * (u + up)                                           # face i+1/2
    ql = u + (up - um) / 4; qr = up - (upp - u) / 4
    F = a * np.where(a >= 0, ql, qr)
    return -(F - np.roll(F, 1)) / h + NU * (up - 2 * u + um) / h**2 + np.sin(2 * np.pi * (x - t))

def euler(u, t, dt): return u + dt * L(u, t)
def euler2(u, t, dt): return euler(euler(u, t, dt / 2), t + dt / 2, dt / 2)
def heun(u, t, dt):
    k = L(u, t); return u + dt / 2 * (k + L(u + dt * k, t + dt))
def ssp32(u, t, dt):
    u1 = u + dt / 2 * L(u, t); u2 = u1 + dt / 2 * L(u1, t + dt / 2)
    return u / 3 + 2 / 3 * (u2 + dt / 2 * L(u2, t + dt))

def solve(a, b, eps, dt):
    u = 1.0 + 0.5 * np.sin(2 * np.pi * x)                        # positive speed: no upwind switching
    for s in range(int(round(T / dt))):
        v = a(u, s * dt, dt)
        if eps: v = (1 - eps) * v + eps * b(u, s * dt, dt)
        u = v
    return u

def phi3(d, dt3):
    A = np.array([[k * dt3 / 2, .75 * (k * dt3)**2, .875 * (k * dt3)**3] for k in (4, 2, 1)])
    s = np.abs(A).max(0); c = np.linalg.solve(A / s, np.stack(d)) / s[:, None]
    return np.abs(c[0]).max() * dt3 / 2 / (np.abs(c[1]).max() * .75 * dt3**2)

dts = [1 / 2**k for k in range(9, 14)]
for name, a, b in (("old Heun + eps Euler   ", heun, euler), ("new SSPRK32 + eps Eul x2", ssp32, euler2)):
    for eps in (0.0, 0.001, 0.003, 0.01):
        U = [solve(a, b, eps, dt) for dt in dts]
        d = [U[k] - U[k + 1] for k in range(4)]; n = [np.abs(v).max() for v in d]
        print("%s eps %-6g d4 %.3e r %s phi3 coarse %.4g fine %.4g" % (name, eps, n[3], " ".join("%.3f" % (n[k] / n[k + 1]) for k in range(3)), phi3(d[:3], dts[2]), phi3(d[1:4], dts[3])))
