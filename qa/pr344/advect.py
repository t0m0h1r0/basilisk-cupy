"""E: PR 344 — phi3 on a correct second-order-in-time scheme WITH advection (the case K1 leaves out), and on first order.
1-D periodic viscous Burgers u_t + (u u)_x = nu u_xx with the plan's reconstruction (upstream value + central slope h/2,
face velocity = mean of the neighbours), time by Heun (second order) or forward Euler (first order). dt = 1/512..1/4096."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], "design", "checks"))
import importlib.util
spec = importlib.util.spec_from_file_location("rd", os.path.join(sys.argv[1], "design", "checks", "319_v1_reading.py"))
rd = importlib.util.module_from_spec(spec); spec.loader.exec_module(rd)

def rhs(u, h, nu, switch):
    s = (np.roll(u, -1) - np.roll(u, 1)) / 2.0                      # central slope times h
    uf = 0.5 * (u + np.roll(u, -1))                                 # face i+1/2
    left, right = u + 0.5 * s, np.roll(u - 0.5 * s, -1)
    q = np.where(uf > 0, left, right) if switch else 0.5 * (left + right)
    F = uf * q
    return -(F - np.roll(F, 1)) / h + nu * (np.roll(u, -1) - 2 * u + np.roll(u, 1)) / h ** 2

def run(n, dt, T, mean, nu, scheme, switch=True):
    h = 1.0 / n; x = (np.arange(n) + 0.5) * h
    u = mean + np.sin(2 * np.pi * x)
    for _ in range(int(round(T / dt))):
        k1 = rhs(u, h, nu, switch)
        u = u + dt * k1 if scheme == "euler" else u + 0.5 * dt * (k1 + rhs(u + dt * k1, h, nu, switch))
    return u

DT = [1 / 512, 1 / 1024, 1 / 2048, 1 / 4096]
for scheme in ("heun (2nd order)", "euler (1st order)"):
    for switch in (True, False):
        for mean in (1.5, 0.3, 0.0):
            for T in (0.125, 0.25, 0.5):
                for nu in (0.01,):
                    out = {}
                    for n in (64, 128):
                        if nu * DT[0] * n * n > 0.45: out = None; break
                        us = [run(n, dt, T, mean, nu, scheme.split()[0], switch) for dt in DT]
                        out[n] = [us[i] - us[i + 1] for i in range(3)]
                    if not out: continue
                    nn = {n: [np.abs(d).max() for d in out[n]] for n in out}
                    rs = [nn[n][i] / nn[n][i + 1] for n in (64, 128) for i in range(2)]
                    q = [a / b for a, b in zip(nn[64], nn[128])]
                    phi = [rd.fit_fields3(out[n], DT[3]) for n in (64, 128)]
                    kind = "sign change" if mean < 1 else "one sign"
                    print("%-18s %-14s mean %-4g (%s) T %-5g | r %.2f..%.2f q min %.2f | phi3 N64 %.3g N128 %.3g | %s%s" % (
                        scheme, "upwind switch" if switch else "no switch", mean, kind, T, min(rs), max(rs), min(q), phi[0], phi[1],
                        rd.verdict(rs, q), "  <- phi3 > 0.1: stop" if max(phi) > 0.1 else ""))
