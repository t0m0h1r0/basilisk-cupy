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

def rule(c, f):                                   # design/319 11.2 at 796b54a
    if f <= 0.1: return "pass"
    return "STOP" if np.isfinite(f / c) and f / c >= 1.5 else "unverifiable"

def case(mean, nu, T, first, switch, eps):
    DT = [1 / (first * 2 ** k) for k in range(5)]
    out = {}
    for n in (64, 128):
        us = []
        for dt in DT:
            u = run(n, dt, T, mean, nu, "heun", switch)
            if eps: u = (1 - eps) * u + eps * run(n, dt, T, mean, nu, "euler", switch)
            us.append(u)
        out[n] = [us[i] - us[i + 1] for i in range(4)]
    res = []
    for n in (64, 128):
        c = rd.fit_fields3(out[n][0:3], DT[3]); f = rd.fit_fields3(out[n][1:4], DT[4]); res.append((c, f, rule(c, f)))
    nn = {n: [np.abs(d).max() for d in out[n]] for n in out}
    rs = [nn[n][i] / nn[n][i + 1] for n in (64, 128) for i in range(3)]
    return rs, res

print("five dt, correct second-order Heun (eps = 0) and with forward Euler mixed in (whole run, share eps); N = 64, 128")
for eps in (0.0, 0.003, 0.01):
    tally = {}
    for mean, nu in ((1.0, 0.01), (1.5, 0.01), (1.0, 0.02), (0.3, 0.01), (0.0, 0.01)):
        for T in (0.25, 0.5):
            for first in (512, 1024):
                for switch in (False, True):
                    with np.errstate(all="ignore"):
                        rs, res = case(mean, nu, T, first, switch, eps)
                    if not all(np.isfinite(rs)) or max(rs) > 20: tally["unstable, left out"] = tally.get("unstable, left out", 0) + 1; continue
                    worst = "STOP" if any(x[2] == "STOP" for x in res) else "unverifiable" if any(x[2] == "unverifiable" for x in res) else "pass"
                    r_in = all(3.3 <= r <= 4.7 for r in rs)
                    key = ("r inside / " if r_in else "r outside / ") + "phi3 " + worst
                    tally[key] = tally.get(key, 0) + 1
                    if eps == 0 and worst != "pass": print("     eps 0 not passing: mean %g nu %g T %g dt1 1/%d switch %s -> %s" % (mean, nu, T, first, switch, ["coarse %.3f fine %.3f %s" % x for x in res]))
    print("  eps = %-6g %s" % (eps, tally))
