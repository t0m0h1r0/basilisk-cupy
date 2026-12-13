import numpy as np, math, sys, warnings
import s30_integral_force as S30, s38_volfrac_geometry as G38
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr, surface as Sf
warnings.simplefilter("ignore")
R = 0.2
ratio = float(sys.argv[1]); Ns = [int(x) for x in sys.argv[2].split(",")]
EPS = [0.0, 1e-5, 1e-4, 1e-3, 1e-2]; OFF = [(0.0, 0.0), (0.37, 0.21)]; SEEDS = range(6)
def noisy(f, eps, seed):
    if eps == 0.0: return f.copy()
    rng = np.random.default_rng(1000 + seed)
    m = (f > 1e-12) & (f < 1 - 1e-12)
    g = f.copy(); g[m] = np.clip(f[m] + rng.uniform(-eps, eps, size=int(m.sum())), 1e-9, 1 - 1e-9)
    return g
out = {}
for n in Ns:
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio)); h = 1.0 / n
    base = {}
    for (ox, oy) in OFF:
        base[(ox, oy)] = S30.fractions(n, 0.5 + ox * h + 1e-9, 0.5 + oy * h + 1e-9, R)
    for eps in EPS:
        ra, rb, nf = [], [], 0
        for (ox, oy) in OFF:
            for sd in (SEEDS if eps > 0 else [0]):
                f = noisy(base[(ox, oy)], eps, sd + 17 * n)
                G = G38.Geometry(f, 'circle'); nf += len(G.fail)
                ra.append(Gr.residual_acceleration(g, f, *G38.forces(G)))
                Fu, Fv = Sf.tension_force(g, f, 1.0, "hf")
                rb.append(Gr.residual_acceleration(g, f, Fu, Fv))
        out[(n, eps)] = (np.mean(ra), np.mean(rb))
        print("ratio %g N=%3d eps=%.0e  a_⊥ 平均の最大：(A)円に厳密 %.3e  (B)高さ関数+CSF %.3e  当てはめ失敗の延べ %d | Q=a_⊥Δ²/ε：(A) %s (B) %s" % (
            ratio, n, eps, out[(n, eps)][0], out[(n, eps)][1], nf,
            ("%.3g" % (out[(n, eps)][0] * h * h / eps)) if eps > 0 else "-", ("%.3g" % (out[(n, eps)][1] * h * h / eps)) if eps > 0 else "-"), flush=True)
for n in Ns:
    a0 = out[(n, 0.0)]
    for k, nm in ((0, "A"), (1, "B")):
        pts = [(e, out[(n, e)][k]) for e in EPS[2:] if out[(n, e)][k] >= 2 * a0[k]]
        if len(pts) >= 3:
            sl = np.polyfit(np.log([p[0] for p in pts]), np.log([p[1] for p in pts]), 1)[0]
            print("ratio %g N=%d %s：ε の項が背景に勝つ点 %d 個、ε に対する傾き %.2f" % (ratio, n, nm, len(pts), sl))
        else:
            print("ratio %g N=%d %s：ε の項が背景に勝つ点 %d 個（3 点未満：傾きは読めない）" % (ratio, n, nm, len(pts)))
