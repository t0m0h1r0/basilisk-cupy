import sys, math, importlib.util
import numpy as np
repo = sys.argv[1]                                   # python -I w0_e7.py REPO
sys.argv = ["x", repo, "none"]
spec = importlib.util.spec_from_file_location("sp", repo + "/audit/i372/split.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
pi = math.pi
A = 1 + 0.5 * math.sin(3 * 0.5)
S = lambda s: np.sin(pi * s) ** 3
S1 = lambda s: 3 * pi * np.sin(pi * s) ** 2 * np.cos(pi * s)
S2 = lambda s: 3 * pi ** 2 * np.sin(pi * s) * (2 - 3 * np.sin(pi * s) ** 2)
S3 = lambda s: 3 * pi ** 3 * np.cos(pi * s) * (2 - 9 * np.sin(pi * s) ** 2)
u = lambda x, y: A * S(x) * S1(y)
v = lambda x, y: -A * S1(x) * S(y)
lu = lambda x, y: A * (S2(x) * S1(y) + S(x) * S3(y))
lv = lambda x, y: -A * (S3(x) * S(y) + S1(x) * S2(y))
print("A(0.5) = %.4f, (3/2) pi^3 A = %.2f" % (A, 1.5 * pi ** 3 * A))
for n in (32, 64, 128):
    h = 1.0 / n
    # current: cell-centred, library viscosity() form (stress form), exact POINT values and cell averages
    c = m.Cur(n, 0.05)
    xc = (np.arange(n) + 0.5) * h
    X, Y = np.meshgrid(xc, xc, indexing="ij")
    for name, U, V, LU, LV in (("point", u(X, Y), v(X, Y), lu(X, Y), lv(X, Y)),
                               ("avg", c.cellavg(u), c.cellavg(v), c.cellavg(lu), c.cellavg(lv))):
        L = c.L @ np.concatenate([U.ravel(), V.ravel()])
        eu, ev = L[:n * n].reshape(n, n) - LU, L[n * n:].reshape(n, n) - LV
        # rows next to the y walls: u parallel, v normal (corners within 2 cells of the x walls left out)
        par = np.abs(eu[2:-2][:, [0, -1]]).max(); nor = np.abs(ev[2:-2][:, [0, -1]]).max()
        print("current N=%-4d %-5s parallel %.3e  normal %.3e  | interior %.3e" % (n, name, par, nor, np.abs(eu[2:-2, 2:-2]).max()))
    # prototype: u faces (n+1, n), walls y: rows j = 0, n-1
    p = m.Pro(n, 0.05)
    Uf, Vf = u(p.Xu, p.Yu), v(p.Xv, p.Yv)
    Uf[0] = Uf[-1] = 0; Vf[:, 0] = Vf[:, -1] = 0
    Lu, Lv = p.g.lap(Uf, Vf)
    par = np.abs((Lu - lu(p.Xu, p.Yu))[2:-2][:, [0, -1]]).max()
    nor = np.abs((Lv - lv(p.Xv, p.Yv))[2:-2][:, [1, -2]]).max()
    print("proto   N=%-4d point parallel %.3e  normal %.3e" % (n, par, nor))
