import sys
import numpy as np
P = sys.argv[1]          # cav (lid u = 1) or reg (lid u = 16 x^2 (1 - x)^2)
for nu in (4, 0.1):
    ref = {nm: np.load("%s_%s_%g_0.015625.npy" % (P, nm, nu)) for nm in ("v2i", "d1", "c")}
    print("%s nu %g N=32: |ref(c) - ref(v2i)| mean %.2e; |ref(d1) - ref(v2i)| mean %.2e; |u|max of ref(v2i) %.4f" % (
        P, nu, np.abs(ref["c"] - ref["v2i"]).mean(), np.abs(ref["d1"] - ref["v2i"]).mean(), np.abs(ref["v2i"]).max()))
    for nm in ("c", "d1", "v2i"):
        u = [np.load("%s_%s_%g_%g.npy" % (P, nm, nu, c)) for c in (0.5, 0.25, 0.125, 0.0625)]
        d = [np.abs(x - ref[nm]) for x in u]
        print("  %-4s |u - own CFL 1/64| at CFL .5/.25/.125/.0625  mean: %s  max: %s  interior(>=4) max: %s" % (
            nm, " ".join("%.2e" % x.mean() for x in d), " ".join("%.2e" % x.max() for x in d),
            " ".join("%.2e" % x[4:-4, 4:-4].max() for x in d)))
