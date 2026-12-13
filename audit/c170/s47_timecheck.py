import numpy as np, s47_space as S
N = 32; a = 0.0
xs = {}
for ns in (1024, 2048, 4096):
    xs[ns] = S.march(N, 1000.0, a, ns, 'band')[0]; xf = S.march(2 * N, 1000.0, a, ns, 'band')[0]
    dsp = S.norms(xs[ns], S.restrict(xf, 2 * N), N, a, 1000.0)
    print("nstep %d：N=32 vs 64 の空間の差 L∞ %.3e 局所 L2 %.3e 全体 %.3e" % (ns, *dsp), flush=True)
for q, nm in ((0, "L∞"), ):
    pass
print("時間の差（N=32）：nstep 1024 vs 2048：L∞ %.3e、2048 vs 4096：L∞ %.3e、全体 L2 %.3e" % (np.abs(xs[1024] - xs[2048]).max(), np.abs(xs[2048] - xs[4096]).max(), np.linalg.norm(xs[2048] - xs[4096]) / np.sqrt(N)), flush=True)
