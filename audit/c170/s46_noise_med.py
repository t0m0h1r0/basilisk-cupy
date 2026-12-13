import numpy as np, math, sys, warnings
import s30_integral_force as S30, s38_volfrac_geometry as G38
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr, surface as Sf
warnings.simplefilter("ignore")
R = 0.2
ratio = float(sys.argv[1]); Ns = [int(x) for x in sys.argv[2].split(",")]
EPS = [1e-5, 1e-4, 1e-3, 1e-2]; OFF = [(0.0, 0.0), (0.37, 0.21)]; SEEDS = range(6)
# 後付けの分布の読み（流す前の固定の外）：12 本（2 offset × 6 種）の a_⊥ を全部出し、中央値と「中央値の 20 倍を超える本数」を書く
def noisy(f, eps, seed):
    if eps == 0.0: return f.copy()
    rng = np.random.default_rng(1000 + seed)
    m = (f > 1e-12) & (f < 1 - 1e-12)
    g = f.copy(); g[m] = np.clip(f[m] + rng.uniform(-eps, eps, size=int(m.sum())), 1e-9, 1 - 1e-9)
    return g
for n in Ns:
    g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio)); h = 1.0 / n
    base = {o: S30.fractions(n, 0.5 + o[0] * h + 1e-9, 0.5 + o[1] * h + 1e-9, R) for o in OFF}
    for eps in EPS:
        ra, rb = [], []
        for o in OFF:
            for sd in SEEDS:
                f = noisy(base[o], eps, sd + 17 * n)
                G = G38.Geometry(f, 'circle'); ra.append(Gr.residual_acceleration(g, f, *G38.forces(G)))
                Fu, Fv = Sf.tension_force(g, f, 1.0, "hf"); rb.append(Gr.residual_acceleration(g, f, Fu, Fv))
        ra, rb = np.array(ra), np.array(rb)
        print("ratio %g N=%3d eps=%.0e  (A) 中央値 %.3e（Q=%.3g）最大 %.3e、中央値の 20 倍超 %d/12 本 | (B) 中央値 %.3e（Q=%.3g）最大 %.3e、20 倍超 %d/12 本" % (
            ratio, n, eps, np.median(ra), np.median(ra) * h * h / eps, ra.max(), int((ra > 20 * np.median(ra)).sum()),
            np.median(rb), np.median(rb) * h * h / eps, rb.max(), int((rb > 20 * np.median(rb)).sum())), flush=True)
