"""E: the "does not grow" reading of design/198 8.8 (vii) applied to Q1's synthetic series (design/319 12.6): exponential
growth at rates 0.02..2 per unit time, t in [0, 8], two seeds s and 10 s.  The amplitude is not fixed by 12.6."""
import numpy as np
t = np.linspace(0, 8, 8001)[1:]
def read(series1, series2):
    def mk(x): return np.array([x[(t > k) & (t <= k + 1)].max() for k in range(8)])
    out = []
    absolute = max(series1.max(), series2.max()) <= 1e-6
    gs, sig, m = [], [], []
    for x in (series1, series2):
        mm = mk(x); m.append(mm)
        f = np.maximum(mm, 1e-9)
        gs.append(max(f[k] / f[j] for j in range(1, 8) for k in range(j + 1, 8)))
        sig.append(np.polyfit(np.arange(1, 8) + 0.5, np.log(mm[1:]), 1)[0])
    prop = np.all((m[1][1:] / m[0][1:] >= 3) & (m[1][1:] / m[0][1:] <= 30))
    indep = min(sig) > 0.05 and abs(sig[0] - sig[1]) <= 0.2 * max(sig) and prop
    g = max(gs)
    if not absolute: return "absolute condition violated"
    if g <= 1.5 and not indep: return "no growth"
    if g > 1.5 and indep: return "grows"
    return "DISAGREEMENT (to F)"
rng = np.random.default_rng(0)
for s in (1e-12, 2e-9, 1e-8):
    print("seed s = %g" % s)
    for rate in (0.0, 0.02, 0.05, 0.1, 0.5, 2.0):
        a = s * np.exp(rate * t) * (1 + 0.2 * rng.random(t.size))
        b = 10 * s * np.exp(rate * t) * (1 + 0.2 * rng.random(t.size))
        if rate == 0.0:
            a = s * (1 + 0.2 * rng.random(t.size)); b = 10 * s * (1 + 0.2 * rng.random(t.size))
        print("    rate %-4g -> %s" % (rate, read(a, b)))
