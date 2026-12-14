import sys, math
import numpy as np
import s55_dist as D, s58_fast as FST
N, phi, rho = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]); D.RHO_H = rho
tmax = float(sys.argv[4]) if len(sys.argv) > 4 else 4.0
times = [t for t in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0) if t <= tmax + 1e-12]
m, out = FST.run_times_fast2(N, phi, times)
for t in times:
    u, mu, xb = out[t]; ex = np.sin(2 * math.pi * (m.x - t)); e = u - ex
    mn = math.sqrt(np.sum(mu * e * e) / np.sum(mu * ex * ex)); li = np.abs(e).max(); i = int(np.abs(e).argmax())
    dist = ((xb - m.x[i]) % 1.0) / m.h        # 後ろの縁（xb）から上流（左）への距離（セル単位）：xb − x_i
    print("N=%d phi=%.1f rho=%g t=%g：質量のノルム %.6e L∞ %.6e 最大の誤差のセル：後ろの縁の %+.1f セル上流" % (N, phi, rho, t, mn, li, dist), flush=True)
