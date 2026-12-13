"""取り直し（s48_prereg.md）：1 つの設定（mode・phi・rho・ic・kind・val）の、p（最後の 2 つの対：（32,64）（64,128））。
kind 'mu'：粘度 val（動的粘性一定）で N ＝ 16〜256 を流し、連続する格子の差から。kind 're'：セルのレイノルズ数 val を固定（mu_N ＝ 1/(N val)）：N と 2N を、同じ mu_N で流した差 d_N（N ＝ 16〜128）から。"""
import sys, math
import numpy as np
import s47_space as S
mode, phi, rho, ic, kind, val = sys.argv[1], eval(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5], float(sys.argv[6])
a = phi / 16.0; nstep = 2048
d = {}
if kind == 'mu':
    sol = {N: S.march(N, rho, a, nstep, mode, ic=ic, mu=val)[0] for N in (16, 32, 64, 128, 256)}
    for N in (16, 32, 64, 128): d[N] = S.norms(sol[N], S.restrict(sol[2 * N], 2 * N), N, a, rho)
else:
    for N in (16, 32, 64, 128):
        mu = 1.0 / (N * val)
        xc = S.march(N, rho, a, nstep, mode, ic=ic, mu=mu)[0]; xf = S.march(2 * N, rho, a, nstep, mode, ic=ic, mu=mu)[0]
        d[N] = S.norms(xc, S.restrict(xf, 2 * N), N, a, rho)
for N in (16, 32, 64, 128): print("   d_%d：L∞ %.3e 局所 L2 %.3e 全体 L2 %.3e" % ((N,) + tuple(d[N])))
for N in (16, 32, 64):
    print("   次数 (%d,%d)：L∞ %.2f 局所 L2 %.2f 全体 L2 %.2f" % (N, 2 * N, *[math.log2(d[N][q] / d[2 * N][q]) for q in range(3)]))
