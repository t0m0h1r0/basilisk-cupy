"""監修 #214：強制のある定常解。一次元の拡散 u_t = nu u_yy + F（粘着壁、セル中心の 2 次の差分）で、
後退 Euler の分割 u <- V(u + dt F) と、V2-S の u <- S(S u + dt F)（S = SDIRK2 の半ステップ）の不動点を、離散の厳密な定常解と比べる。"""
import numpy as np

g = 1.0 - 1.0 / np.sqrt(2.0)


def lap(n):
    h = 1.0 / n
    L = np.zeros((n, n))
    for j in range(n):
        L[j, j] = -2.0
        if j > 0:
            L[j, j - 1] = 1.0
        else:
            L[j, j] -= 1.0
        if j < n - 1:
            L[j, j + 1] = 1.0
        else:
            L[j, j] -= 1.0
    return L / h**2


def steady(n, nu, dt, F):
    I = np.eye(n)
    L = nu * lap(n)
    exact = np.linalg.solve(-L, F)

    def S(tau):                      # the one-step matrix of SDIRK2 for u' = L u
        A = np.linalg.inv(I - g * tau * L)
        U1 = A
        return A @ (I + (1 - g) / g * (U1 - I))

    R = S(dt / 2)
    v2s = np.linalg.solve(I - R @ R, R @ (dt * F))
    V = np.linalg.inv(I - dt * L)
    be = np.linalg.solve(I - V, V @ (dt * F))
    return exact, be, v2s


print("uniform force (Poiseuille), light phase nu = 0.18, dt = 0.5/N (CFL 0.5, U = 1)")
for n in (32, 64, 128, 256):
    for nu in (0.01, 0.18):
        dt = 0.5 / n
        e, be, s = steady(n, nu, dt, np.ones(n))
        print("N %4d nu %.2f kappa %5.1f | BE max err/umax %.1e | V2-S max err/umax %.2e  near wall u/exact %.3f"
              % (n, nu, nu * dt * n**2, np.abs(be - e).max() / e.max(), np.abs(s - e).max() / e.max(), s[0] / e[0]))
print("force in one cell next to the wall (a sharp structure: interface force, wall layer), N = 64, nu = 0.18")
n = 64
for dtn in (0.5, 0.1, 0.02):
    F = np.zeros(n)
    F[n // 2] = 1.0
    e, be, s = steady(n, 0.18, dtn / n, F)
    print("dtN %.2f kappa %5.1f | at the forced cell: V2-S / exact %.3f, BE / exact %.3f; max|V2-S - exact| / max exact %.2f"
          % (dtn, 0.18 * dtn * n, s[n // 2] / e[n // 2], be[n // 2] / e[n // 2], np.abs(s - e).max() / np.abs(e).max()))
print("single stiff mode: V2-S steady / exact =  R z / (1 - R^2),  z = lambda dt")
for z in (0.1, 1.0, 3.0, 4.83, 10.0, 30.0, 100.0, 1000.0):
    w = -z / 2
    R = (1 + (1 - 2 * g) * w) / (1 - g * w) ** 2
    print("  z %7.2f  %.3f" % (z, R * z / (1 - R * R)))
print("E-5 reading (fixed N = 32, dt halved), and fixed CFL up to N = 1024")
n = 32
for nu in (0.01, 0.18):
    errs = []
    for dtn in (0.5, 0.25, 0.125, 0.0625):
        e, be, s = steady(n, nu, dtn / n, np.ones(n))
        errs.append(np.abs(s - e).max() / e.max())
    print("nu %.2f N=32 dt halving: errors" % nu, " ".join("%.2e" % x for x in errs), "ratios", " ".join("%.2f" % (a / b) for a, b in zip(errs, errs[1:])))
for nu in (0.01, 0.18):
    errs = []
    for n in (64, 128, 256, 512, 1024):
        e, be, s = steady(n, nu, 0.5 / n, np.ones(n))
        errs.append(np.abs(s - e).max() / e.max())
    print("nu %.2f CFL 0.5 N=64..1024: errors" % nu, " ".join("%.2e" % x for x in errs), "ratios", " ".join("%.2f" % (a / b) for a, b in zip(errs, errs[1:])))
