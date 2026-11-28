"""監修：k1.py の記録で、短いステップの後の「1 ステップおきの上下」の振幅と、2 ステップ平均の差を追う。"""
import sys, warnings
import numpy as np
sys.path.insert(0, "audit/pr224")
import multiprocessing as mp
import k1

if __name__ == "__main__":
    NM = sys.argv[1] if len(sys.argv) > 1 else "d1"
    J = [(NM, None), (NM, 1e-3), (NM, 1e-7)]
    with mp.get_context("spawn").Pool(len(J), maxtasksperchild=1) as pool:
        out = {a: (m, np.array(l)) for a, m, l in pool.map(k1.job, J)}
    base = out[(NM, None)][1]
    for g in (None, 1e-3, 1e-7):
        l = out[(NM, g)][1]
        l = l[l[:, 2] > 0.5 * 3.5e-3]          # drop the short steps
        for col, name in ((3, "max"), (4, "rms")):
            t, e = l[:, 1], l[:, col]
            zig = np.r_[0.0, np.abs(e[1:-1] - 0.5 * (e[:-2] + e[2:])) / e[1:-1], 0.0]     # half the 2-step zig-zag
            mean = np.r_[e[0], 0.25 * e[:-2] + 0.5 * e[1:-1] + 0.25 * e[2:], e[-1]]
            tb, eb = base[:, 1], base[:, col]
            mb = np.r_[eb[0], 0.25 * eb[:-2] + 0.5 * eb[1:-1] + 0.25 * eb[2:], eb[-1]]
            rel = mean / np.interp(t, tb, mb) - 1.0
            row = lambda a: " ".join("%+.3f" % a[np.argmin(np.abs(t - s))] for s in (0.07, 0.095, 0.108, 0.13, 0.16, 0.19, 0.22, 0.242))
            print("gap %-6s %s  zig-zag/err  : %s" % (g, name, row(zig)))
            print("gap %-6s %s  mean vs none : %s" % (g, name, row(rel)))
