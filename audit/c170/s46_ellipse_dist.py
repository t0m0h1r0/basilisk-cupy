# 後付けの分布の読み（流す前の固定の外。s46_prereg.md の (i) は最大の傾きで固定済み）：Δa の面ごとの分布（界面に触れる面）と、跳び（Δa ≥ 0.1/h²）の面の数
import numpy as np, sys, warnings
import s46_ellipse as E, s38_volfrac_geometry as G38
from prototypes.mac_v3.grid3 import Grid3
warnings.simplefilter("ignore")
a, b = 0.24, 0.16; n = int(sys.argv[1]); h = 1.0 / n; g = Grid3(n, True, True, rho=(1.0, 1.0))
for (ox, oy) in [(0.0, 0.0), (0.37, 0.21)]:
    cx, cy = 0.5 + ox * h + 1e-9, 0.5 + oy * h + 1e-9
    f = E.ell_fractions(n, cx, cy, a, b); G = G38.Geometry(f, 'circle'); FA = G38.forces(G); FE = E.exact_forces_ellipse(n, cx, cy, a, b)
    mu, mv = g.face_mass(f)
    du, dv = g.V * (FA[0] - FE[0]) / mu, g.V * (FA[1] - FE[1]) / mv
    d = np.concatenate([np.abs(du).ravel(), np.abs(dv).ravel()]); d = d[d > 1e-9]
    print("N=%d offset (%g,%g)：Δa の分位（50・90・99%%・最大）%s、跳び（≥0.1/h²=%.0f）の面 %d、界面に触れる面 %d、当てはめ失敗 %d" % (
        n, ox, oy, ["%.3g" % x for x in np.percentile(d, [50, 90, 99, 100])], 0.1 / h / h, int((d >= 0.1 / h / h).sum()), d.size, len(G.fail)), flush=True)
