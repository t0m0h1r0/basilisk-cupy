import numpy as np, warnings, sys
import s30_integral_force as S30, s38_volfrac_geometry as G38
from prototypes.mac_v3.grid3 import Grid3
from prototypes.mac_v3 import gravity as Gr
warnings.simplefilter("ignore")
n = int(sys.argv[1]); eps = float(sys.argv[2]); h = 1.0 / n
f0 = S30.fractions(n, 0.5 + 1e-9, 0.5 + 1e-9, 0.2)
rng = np.random.default_rng(1000 + 17 * n)
m = (f0 > 1e-12) & (f0 < 1 - 1e-12); f = f0.copy(); f[m] = np.clip(f0[m] + rng.uniform(-eps, eps, int(m.sum())), 1e-9, 1 - 1e-9)
F0 = G38.forces(G38.Geometry(f0, 'circle')); F1 = G38.forces(G38.Geometry(f, 'circle'))
d = np.maximum(np.abs(F1[0] - F0[0]), np.abs(F1[1] - F0[1]))
print("N=%d eps=%.0e：力の差の最大 %.3e（1/h²=%.0f）、差 ≥ 0.2/h² の面の数 %d、差 ≥ 0.2/h² の面の数 / 界面のセル数 = %d/%d" % (n, eps, d.max(), 1 / h / h, int((d >= 0.2 / h / h).sum()), int((d >= 0.2 / h / h).sum()), int(m.sum())))
print("   差の分位（中央値・90%%・99%%・最大）：%s" % np.percentile(d[d > 0], [50, 90, 99, 100]))
