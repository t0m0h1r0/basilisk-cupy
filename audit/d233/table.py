import numpy as np
SCHEMES = (("current (c)", "reg_c"), ("d1+BE", "reg_d1"), ("d1+BE, viscous step given saved g", "inc_d1inc"),
           ("V2-I", "reg_v2i"), ("V2-I, viscous step given saved g", "inc_v2iinc"))
for nu in (4, 0.1):
    refc = np.load("reg_c_%g_0.015625.npy" % nu)
    print("lid 16x^2(1-x)^2, N=32, nu %g: mean |u - own CFL 1/64| at CFL .5/.25/.125/.0625 ; max at CFL .5 ; mean |own ref - current's ref|" % nu)
    for name, p in SCHEMES:
        ref = np.load("%s_%g_0.015625.npy" % (p, nu))
        u = [np.load("%s_%g_%g.npy" % (p, nu, c)) for c in (0.5, 0.25, 0.125, 0.0625)]
        print("  %-36s %s ; %.2e ; %.2e" % (name, " ".join("%.2e" % np.abs(x - ref).mean() for x in u), np.abs(u[0] - ref).max(),
                                             np.abs(ref - refc).mean()))
