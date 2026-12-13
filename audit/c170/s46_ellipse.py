import numpy as np, math, sys, warnings
from scipy.integrate import quad
import s30_integral_force as S30, s33_exact_geometry as E33, s38_volfrac_geometry as G38
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr
warnings.simplefilter("ignore")
def ell_fractions(n, cx, cy, a, b):
    h = 1.0 / n; f = np.zeros((n, n))
    ins = lambda x, y: ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 < 1.0
    for i in range(n):
        for j in range(n):
            x0, y0, x1, y1 = i * h, j * h, (i + 1) * h, (j + 1) * h
            if x1 < cx - a or x0 > cx + a or y1 < cy - b or y0 > cy + b: continue
            if all(ins(x, y) for x in (x0, x1) for y in (y0, y1)): f[i, j] = 1.0; continue
            lo, hi = max(x0, cx - a), min(x1, cx + a)
            def g(x):
                s = b * math.sqrt(max(0.0, 1.0 - ((x - cx) / a) ** 2))
                return min(max(cy + s, y0), y1) - min(max(cy - s, y0), y1)
            pts = []
            for Y in (y0, y1):
                q = 1.0 - ((Y - cy) / b) ** 2
                if q > 0:
                    for sg in (1, -1):
                        xx = cx + sg * a * math.sqrt(q)
                        if lo < xx < hi: pts.append(xx)
            f[i, j] = quad(g, lo, hi, points=sorted(pts) or None, epsabs=1e-15, epsrel=1e-14, limit=200)[0] / (h * h)
    return f
def kap_t(a, b, t): return a * b / (a * a * math.sin(t) ** 2 + b * b * math.cos(t) ** 2) ** 1.5
def exact_forces_ellipse(n, cx, cy, a, b, sigma=1.0):
    h = 1.0 / n; xc = (np.arange(n) + 0.5) * h
    Sxx = np.zeros((n, n)); Syy = np.zeros((n, n)); Sxy = np.zeros((n, n)); Syx = np.zeros((n, n))
    def node(x, y):
        nx, ny = (x - cx) / a ** 2, (y - cy) / b ** 2; nn = math.hypot(nx, ny)
        t = math.atan2((y - cy) / b, (x - cx) / a)
        return (nx / nn, ny / nn), kap_t(a, b, t)
    def cross_vert(x0, ya, yb):
        q = 1.0 - ((x0 - cx) / a) ** 2
        if q < 0: return []
        out = []
        for s in (1, -1):
            y = cy + s * b * math.sqrt(q)
            if min(ya, yb) <= y <= max(ya, yb): out.append((y,) + node(x0, y))
        return out
    def cross_horiz(y0, xa, xb):
        q = 1.0 - ((y0 - cy) / b) ** 2
        if q < 0: return []
        out = []
        for s in (1, -1):
            x = cx + s * a * math.sqrt(q)
            if min(xa, xb) <= x <= max(xa, xb): out.append((x,) + node(x, y0))
        return out
    sg = lambda x0, y0: np.sign(((x0 - cx) / a) ** 2 + ((y0 - cy) / b) ** 2 - 1.0)
    for i in range(n):
        for j in range(n):
            x0, y0 = xc[i], xc[j]; dc = sg(x0, y0)
            for k in (-1, 1):
                for (y, nv, kp) in cross_vert(x0, y0, y0 + k * h):
                    t = (y - y0) / (k * h)
                    if 0.0 < t <= 0.5: Sxx[i, j] += sigma * (abs(nv[1]) / h - dc * kp * (0.5 - t))
                for (x, nv, kp) in cross_horiz(y0, x0, x0 + k * h):
                    t = (x - x0) / (k * h)
                    if 0.0 < t <= 0.5: Syy[i, j] += sigma * (abs(nv[0]) / h - dc * kp * (0.5 - t))
            xv, yv = i * h, j * h
            for (x, nv, kp) in cross_horiz(yv, xc[i - 1] - (1.0 if i == 0 else 0.0), xc[i]):
                Sxy[i, j] += -sigma * np.sign(nv[0]) * nv[1] / h
            for (y, nv, kp) in cross_vert(xv, xc[j - 1] - (1.0 if j == 0 else 0.0), xc[j]):
                Syx[i, j] += -sigma * np.sign(nv[1]) * nv[0] / h
    sh = lambda A, p, q: np.roll(np.roll(A, -p, 0), -q, 1)
    return (Sxx - sh(Sxx, -1, 0) + sh(Sxy, 0, 1) - Sxy) / h, (Syy - sh(Syy, 0, -1) + sh(Syx, 1, 0) - Syx) / h
def ks_max(a, b):
    t = np.linspace(0, 2 * math.pi, 200001); k = a * b / (a * a * np.sin(t) ** 2 + b * b * np.cos(t) ** 2) ** 1.5
    s = np.concatenate([[0], np.cumsum(np.hypot(a * np.sin(t[:-1]), b * np.cos(t[:-1])) * np.diff(t))])
    return float(np.max(np.abs(np.gradient(k, s))))
if __name__ == "__main__":
    if sys.argv[1] == "tools":
        # 道具の行：円（a=b）で、厳密な面積と（s30）・s33 の厳密な力と一致
        for n in (32, 64):
            h = 1.0 / n; cx, cy = 0.5 + 0.21 * h + 1e-9, 0.5 + 0.07 * h + 1e-9
            f1 = ell_fractions(n, cx, cy, 0.2, 0.2); f0 = S30.fractions(n, cx, cy, 0.2)
            F1 = exact_forces_ellipse(n, cx, cy, 0.2, 0.2); F0 = E33.exact_forces(n, cx, cy, 0.2)
            G = G38.Geometry(f0, 'circle'); FA = G38.forces(G); g = Grid3(n, True, True, rho=(1.0, 1.0))
            mu, mv = g.face_mass(f0)
            print("TOOLS N=%d 面積の差 %.1e 力の差（楕円版−s33）%.1e 当てはめ失敗 %d (A)−(E) の加速度の差 %.1e" % (
                n, np.abs(f1 - f0).max(), max(np.abs(F1[0] - F0[0]).max(), np.abs(F1[1] - F0[1]).max()), len(G.fail),
                max(np.abs(g.V * (FA[0] - F1[0]) / mu).max(), np.abs(g.V * (FA[1] - F1[1]) / mv).max())), flush=True)
        sys.exit(0)
    ratio = float(sys.argv[1]); Ns = [int(x) for x in sys.argv[2].split(",")]
    a, b = 0.24, 0.16; ks = ks_max(a, b); print("κ_s の最大 %.4f（楕円 a=%.2f b=%.2f）" % (ks, a, b))
    OFF = [(0.0, 0.0), (0.37, 0.21)]; res = {}
    for n in Ns:
        g = Grid3(n, True, True, rho=(1.0, 1.0 / ratio)); h = 1.0 / n; ds = []; dp = []; nf = 0
        for (ox, oy) in OFF:
            cx, cy = 0.5 + ox * h + 1e-9, 0.5 + oy * h + 1e-9
            f = ell_fractions(n, cx, cy, a, b)
            G = G38.Geometry(f, 'circle'); nf += len(G.fail); FA = G38.forces(G); FE = exact_forces_ellipse(n, cx, cy, a, b)
            mu, mv = g.face_mass(f)
            du, dv = g.V * (FA[0] - FE[0]) / mu, g.V * (FA[1] - FE[1]) / mv
            ds.append(max(np.abs(du).max(), np.abs(dv).max()))
            dp.append(Gr.residual_acceleration(g, f, FA[0] - FE[0], FA[1] - FE[1]))
        res[n] = (max(ds), max(dp))
        print("ratio %g N=%3d  Δa（円に厳密な当てはめ − 厳密な幾何）：射影なしの最大 %.3e、射影した最大 %.3e、当てはめ失敗の延べ %d  ［κ_s/8=%.3f κ_s/2=%.3f］" % (ratio, n, res[n][0], res[n][1], nf, ks / 8, ks / 2), flush=True)
    ns = sorted(Ns)
    if len(ns) >= 3:
        for k, nm in ((0, "射影なし"), (1, "射影した")):
            print("ratio %g 傾き（log Δa 対 log(1/N)）%s：%.2f" % (ratio, nm, np.polyfit(np.log([1.0 / n for n in ns]), np.log([res[n][k] for n in ns]), 1)[0]))
