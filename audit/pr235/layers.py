"""監修：R10 の非定常の厳密解（cases/r0_layers_exact.py）を、独立の 1 次元の差分（セル中心、面の粘性は調和平均、
界面を細かい格子の面に置く、TR-BDF2 の代わりに Richardson した後退 Euler）と比べる。usage: PYTHONPATH=. python audit/pr235/layers.py"""
import numpy as np
from scipy.linalg import solve_banded
from cases.r0_layers_exact import Layers


def fd(kind, drive, yi, rho, mu, t_end, m, steps):
    h = 1.0 / m
    y = (np.arange(m) + 0.5) * h
    r = np.where(y < yi, rho[0], rho[1])
    mc = np.where(y < yi, mu[0], mu[1])
    mf = 2 * mc[1:] * mc[:-1] / (mc[1:] + mc[:-1])
    mf = np.r_[mc[0], mf, mc[-1]]
    ub, ut = (-0.5, 0.5) if kind == "couette" else (0.0, 0.0)
    force = np.zeros(m) if kind == "couette" else (r * 1.0 if drive == "accel" else np.ones(m))
    diag = np.zeros(m)
    diag += mf[1:] / h**2 + mf[:-1] / h**2
    diag[0] += mf[0] / h**2
    diag[-1] += mf[-1] / h**2
    src = force.copy()
    src[0] += 2 * mf[0] * ub / h**2
    src[-1] += 2 * mf[-1] * ut / h**2

    def run(n_steps):
        dt = t_end / n_steps
        ab = np.zeros((3, m))
        ab[1] = r / dt + diag
        ab[0, 1:] = -mf[1:-1] / h**2
        ab[2, :-1] = -mf[1:-1] / h**2
        u = np.zeros(m)
        for _ in range(n_steps):
            u = solve_banded((1, 1), ab, r / dt * u + src)
        return u

    return 2 * run(2 * steps) - run(steps)          # Richardson: second order in time


for ratio in ((1000.0, 55.0), (1.0, 55.0)):
    for kind, drive in (("couette", "accel"), ("poiseuille", "force"), ("poiseuille", "accel")):
        n = 16
        yi = 0.5 + 0.3 / n
        rho, mu = (1.0, 1.0 / ratio[0]), (1.0, 1.0 / ratio[1])
        ex = Layers(kind, yi, rho=rho, mu=mu, drive=drive)
        tau = ex.slowest_time()
        out = []
        for frac in (0.25, 1.0):
            a = ex.cell_averages(n, frac * tau)
            b = fd(kind, drive, yi, rho, mu, frac * tau, 3200, 2000).reshape(n, -1).mean(1)
            out.append("t=%.2f tau: max diff %.1e (max u %.2e)" % (frac, np.abs(a - b).max(), np.abs(b).max()))
        print("ratio %-12s %-10s %-6s tau %.3g | %s" % (ratio, kind, drive, tau, " | ".join(out)))
