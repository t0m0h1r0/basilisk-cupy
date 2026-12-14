import sys, math
import numpy as np
import s55_dist as D
base, phi, rho = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); D.RHO_H = rho
Ns = [int(x) for x in sys.argv[4].split(",")]
res = {}
for N in Ns:
    en, linf, dE, _ = D.run(N, phi, base)
    res[N] = (en, linf, dE)
    print("base %s phi %.1f rho %g N=%d：質量のノルム %.4e、L∞ %.4e、エネルギーの変化(相対) %+.3e" % (base, phi, rho, N, en, linf, dE), flush=True)
ks = sorted(res)
print("次数（質量のノルム）：", " ".join("(%d,%d) %.2f" % (a, 2 * a, math.log2(res[a][0] / res[2 * a][0])) for a in ks[:-1] if 2 * a in res), "| L∞：", " ".join("%.2f" % math.log2(res[a][1] / res[2 * a][1]) for a in ks[:-1] if 2 * a in res))
