import sys, math
import s55_dist as D
phi = float(sys.argv[1]); D.RHO_H = 1000.0
res = {}
for N in (16, 32, 64, 128):
    en, linf, dE, _ = D.run(N, phi, "4pt", dband=True, dflux=True, wwin=3.0)
    res[N] = (en, linf, dE)
    print("D 合わせ phi %.1f N=%d：質量のノルム %.4e、L∞ %.4e、エネルギーの変化 %+.3e" % (phi, N, en, linf, dE), flush=True)
print("次数（質量のノルム）：", " ".join("(%d,%d) %.2f" % (a, 2 * a, math.log2(res[a][0] / res[2 * a][0])) for a in (16, 32, 64)), "| L∞：", " ".join("%.2f" % math.log2(res[a][1] / res[2 * a][1]) for a in (16, 32, 64)))
