"""E: first-step level of the synthetic run (as in qa/pr298b)."""
import math
import model as M

def parts(p, ns, dt):
    a = M.amplitude(p, p["c"] * 1e-12)
    i = max(1, int(round(dt / (M.T[1] - M.T[0]))))
    d = p["two"] * 1e-12 * math.exp(-M.T[i] / p["tau2"]) if p["two"] else 0.0
    return math.sqrt(math.sqrt(a[i] ** 2 + d ** 2) ** 2 + ns ** 2)

