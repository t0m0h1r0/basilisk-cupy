"""S-β2（続き）：1 周期の源 g_h を、窓の替わる時刻（縁が節点の中間を通る時刻）で区切った区間ごとの寄与に分ける。
e' = A(t) e − τ(t)、τ = w' − A w、w(t) = sin 2π(x_i − t)（格子上の厳密解）。区間 j の生成 s_j（零から出発した解）を、残りの区間で運んで g_j = P Φ_{>j} s_j、g = Σ g_j（s68 の g と照合）。
各区間の累積 e_N^{(j)} = Σ_{k<N} Ψ^k g_j の質量のノルムを、シュール分解（正規）で。使い方：python s71_segments.py <kind> <N>"""
import math, sys, numpy as np, scipy.linalg as sl
from scipy.integrate import solve_ivp
import s68_beta1 as B
kind, N = sys.argv[1], int(sys.argv[2])
m = B._model(kind, N, 0.5); ts = B._times(m, N); x = np.arange(N) / N; h = 1.0 / N
w = lambda t: np.sin(2 * np.pi * (x - t)); wd = lambda t: -2 * np.pi * np.cos(2 * np.pi * (x - t))
Af = lambda t: m.Ks(t)[0]
def tau(t): return wd(t) - Af(t) @ w(t)
opt = dict(method="Radau", rtol=1e-11, atol=1e-13)
s = []
for a, b in zip(ts[:-1], ts[1:]):
    s.append(solve_ivp(lambda t, e: Af(t) @ e - tau(t), (a, b), np.zeros(N), jac=lambda t, e: Af(t), **opt).y[:, -1])
gj = []
for j in range(len(s)):
    v = s[j].copy()
    for a, b in zip(ts[j + 1:-1], ts[j + 2:]):
        v = solve_ivp(lambda t, e: Af(t) @ e, (a, b), v, jac=lambda t, e: Af(t), **opt).y[:, -1]
    gj.append(-np.roll(v, -1))          # g = u* − Ψ u* = −P e(h)（e = u − w、w(0) = u*、P w(h) = u*）
g = np.sum(gj, axis=0); z = np.load('s68_out/psi_%s_%d_0.5.npz' % (kind, N)); g0, Psi, mu0 = z['g'], z['Psi'], z['mu0']
print("%s N=%d：区間 %d 個。Σ g_j と s68 の g の差 %.1e（‖g‖∞ %.3e）" % (kind, N, len(gj), np.abs(g - g0).max(), np.abs(g0).max()))
sm = np.sqrt(mu0); Q = sm[:, None] * Psi / sm[None, :]; T, Zs = sl.schur(Q.astype(complex), output='complex'); lam = np.diag(T)
W = lambda mm: np.where(np.abs(1 - lam) > 1e-12, (1 - lam ** mm) / (1 - lam), mm)
E = []
for j in range(len(gj)):
    c = Zs.conj().T @ (sm * gj[j]); E.append(Zs @ (W(N) * c))      # M^{1/2}-空間の累積
Etot = Zs @ (W(N) * (Zs.conj().T @ (sm * g0)))
ref = np.linalg.norm(sm * np.sin(2 * np.pi * x))
print("区間 | t/h の始め→終わり | ‖g_j‖_M | ‖e_N^{(j)}‖_M/‖u*‖_M | 全体への実部の寄与（⟨e^{(j)}, e⟩/‖e‖²）")
nt = np.linalg.norm(Etot) ** 2
for j, (a, b) in enumerate(zip(ts[:-1], ts[1:])):
    print("  %2d | %.3f → %.3f | %.3e | %.3e | %+.3f" % (j, a / h, b / h, np.linalg.norm(sm * gj[j]), np.linalg.norm(E[j]) / ref, (np.vdot(E[j], Etot).real) / nt))
print("  全体 ‖e_N‖_M/‖u*‖_M = %.3e、区間の寄与の和 = %.3f" % (np.sqrt(nt) / ref, sum((np.vdot(E[j], Etot).real) / nt for j in range(len(gj)))))
