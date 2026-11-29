# C: classify the holes and test a stricter reading of the linearity intervals (apply wherever S1 >= 10 floor)
import sys, numpy as np, inspect, importlib
sys.path.insert(0, "design/checks")
M = importlib.import_module("264_probe_guard")
src = inspect.getsource(M.f2_state)
alt = src.replace("if k == 0 or (m_1[k] >= 10.0 * floor and m_2[k] >= 10.0 * floor):", "if k == 0 or m_1[k] >= 10.0 * floor:")
assert alt != src
ns = dict(M.__dict__); exec(alt.replace("def f2_state", "def f2_alt"), ns); f2_alt = ns["f2_alt"]
for window, smin, smax, lab in (((0.0, 20.0), 0.03, 12.0, "R5"), ((0.5, 1.0), 1.0, 240.0, "R6")):
    t = M.grid(window); rng = np.random.default_rng(1); n = 0; hole = []; alt_pass = []
    while n < 150000:
        sg = 10 ** rng.uniform(np.log10(smin), np.log10(smax)); beta = 10 ** rng.uniform(-2, 0); c = 10 ** rng.uniform(-1, 0)
        A = 10 ** rng.uniform(-7.5, -1); nu = 10 ** rng.uniform(-15, -8.5); gamma = float(rng.choice((0.0, 0.5, 1.0)))
        zu = bool(rng.integers(2)); mu = 10 ** rng.uniform(np.log10(8 / (window[1]-window[0])), np.log10(800 / (window[1]-window[0])))
        if M.g_index((c + beta * np.exp(np.minimum(sg * t, 600.0))).max(axis=1), 0.0) <= 1.5:
            continue
        n += 1
        st, fired, info = M.f2_state("new", "burst", t, sg, beta, c, A, nu, gamma, zu, mu)
        if st == "PASS" and not fired:
            m1, m2, fl = info["m1"], info["m2"], 3 * info["n0"]
            burst = bool(((m1 >= 10 * fl) & (m2 < m1)).any())      # S2 below S1 somewhere S1 is still large
            hole.append((nu, burst))
            st2, fired2, _ = f2_alt("new", "burst", t, sg, beta, c, A, nu, gamma, zu, mu)
            if st2 == "PASS" and not fired2:
                alt_pass.append((nu, burst))
    print(lab, "guard-PASS:", len(hole), "| with S2 collapsed while S1 large:", sum(b for _, b in hole),
          "| noise 1e-10..1e-9:", sum(1e-10 <= x < 1e-9 for x, _ in hole), "noise < 1e-10:", sum(x < 1e-10 for x, _ in hole))
    print(lab, "  with the stricter linearity intervals:", len(alt_pass), "| of which collapsed:", sum(b for _, b in alt_pass))
# stable (decaying / neutral) cases: cost of the stricter reading
t = M.grid((0.0, 20.0)); import itertools
cnt = {"guard": 0, "alt": 0}
for c, nu, gamma, zu in itertools.product((1.0, 0.1), (1e-15, 1e-13, 1e-11, 1e-10, 1e-9), (0.0, 0.5, 1.0), (True, False)):
    for fn, key in ((M.f2_state, "guard"), (f2_alt, "alt")):
        st, fired, _ = fn("new", "sat", t, 0.0, 1.0, c, 1e-3, nu, gamma, zu, 0.0, 0.0)
        cnt[key] += st == "PASS" and not fired
print("stable (no spike) PASS of 60: current", cnt["guard"], "stricter", cnt["alt"])
