"""B 7682376735 の 3：帯の輸送（提供側の値）の、速度の空間の収束。C の s14 の帯の並進を N 可変に書き直した版（読み方は s47_prereg.md）。"""
import numpy as np, math, sys
from scipy.linalg import null_space
KW = 2 * math.pi * 4
_CACHE = {}
def setup(N):
    if N in _CACHE: return _CACHE[N]
    h = 1.0 / N
    D = np.zeros((2 * N, 4 * N))
    for i in range(N):
        j = (i + 1) % N
        D[i, j] += 1 / h; D[i, i] -= 1 / h; D[i, 3 * N + i] -= KW
        D[N + i, N + j] += 1 / h; D[N + i, N + i] -= 1 / h; D[N + i, 2 * N + i] += KW
    Z = null_space(D)
    _CACHE[N] = (h, D, Z)
    return _CACHE[N]
def cellmass(N, rho, shift, which):
    lo, hi = N / 8 + shift, 3 * N / 8 + shift          # セル単位
    i = np.arange(N, dtype=float)
    a = i - 0.5 if which == 'u' else i
    b = a + 1.0
    ov = np.zeros(N)
    for w in (-N, 0.0, N):
        ov += np.maximum(0.0, np.minimum(b, hi + w) - np.maximum(a, lo + w))
    return 1.0 + (rho - 1.0) * ov                      # セル幅 1 の単位の質量（h は共通因子なので落とす）
def flux(N, m0, m2, C, i0=None):
    i0 = (3 * N) // 4 if i0 is None else i0; F = np.zeros(N); F[i0] = C * m0[i0]
    for j in range(1, N):
        i = (i0 + j) % N; F[i] = F[(i - 1) % N] + m0[i] - m2[i]
    return F
def thetas(N, mode, shift, wcells=2.0):
    """面 i（CV i と i+1 の間）の θ_i。u・v とも CV の並びは同じ（面の位置は u：(i+½)、v：(i+1) セル単位。ブロックごと）。"""
    if mode == 'central': return np.zeros(N), np.zeros(N)
    if mode == 'donor': return np.ones(N), np.ones(N)
    lo, hi = N / 8 + shift, 3 * N / 8 + shift
    i = np.arange(N, dtype=float)
    def win(pos):
        t = np.zeros(N)
        for e in (lo, hi):
            for w in (-N, 0.0, N):
                t = np.maximum(t, (np.abs(pos - (e + w)) <= wcells + 1e-12).astype(float))
        return t
    return win(i + 0.5), win(i + 1.0)                  # u の面、v の面
def ringL(F, theta):
    n = F.size; I = np.eye(n); R = np.roll(I, -1, axis=0)
    FC = F[:, None] * (0.5 * (I + R) - 0.5 * theta[:, None] * (R - I))
    return -(FC - np.roll(FC, 1, axis=0)) + 0.5 * np.diag(F - np.roll(F, 1))
def init_state(N, ic='S', aphys=0.0):
    h, D, Z = setup(N)
    x = np.arange(N) * h
    psi = np.sin(2 * math.pi * x) + 0.3 * np.cos(4 * math.pi * x)
    if ic == 'T':                                       # 界面に沿う速度のせん断：縁（1/8 + a、3/8 + a）の上に、符号が逆の幅 0.06 の山
        def bump(c):
            d = (x - c + 0.5) % 1.0 - 0.5
            return np.exp(-(d / 0.06) ** 2)
        psi = psi + 0.5 * (bump(1 / 8 + aphys) - bump(3 / 8 + aphys))
    du = (np.roll(psi, -1) - psi) / h
    x0 = np.concatenate([psi, np.zeros(N), np.zeros(N), du / KW])
    assert np.abs(np.matmul(D, x0)).max() < 1e-9, '始めの速度が発散 0 でない'
    return np.matmul(Z, np.matmul(Z.T, x0))
def march(N, rho, aphys, nstep, mode, wcells=2.0, ic='S', mu=0.0):
    h, D, Z = setup(N)
    C = N / nstep                                       # 1 ステップの帯の移動（セル）：物理の速さ 1・dt ＝ 1/nstep
    a_cells = aphys * N
    x0 = init_state(N, ic, aphys)
    def M(shift):
        mu, mv = cellmass(N, rho, shift, 'u'), cellmass(N, rho, shift, 'v'); return mu, mv, np.concatenate([mu, mu, mv, mv])
    mu0, mv0, M0 = M(a_cells)
    g = np.sqrt(M0) * x0; res = 0.0
    nrun = nstep // 4                                   # t_end ＝ 1/4（帯は N/4 セル動く）
    for k in range(nrun):
        s0 = a_cells + k * C; s2 = s0 + C
        i0 = int(round(3 * N / 4 + s0 + 0.5 * C)) % N       # 流束の起点：帯の反対側（軽い相で質量が変わらない CV）
        mua, mva, Ma = M(s0); mub, mvb, Mb = M(s2)
        Fu = flux(N, mua, mub, C, i0); Fv = flux(N, mva, mvb, C, i0)
        tu, tv = thetas(N, mode, s0 + 0.5 * C, wcells)
        Lu, Lv = ringL(Fu, tu), ringL(Fv, tv)
        if mu > 0:                                      # 粘性（動的粘性 mu 一定）：1 ステップあたり dt mu/h² (u_{i+1} − 2u_i + u_{i−1}) − dt mu K² u_i（質量はセル単位）
            dt = 1.0 / nstep; I_ = np.eye(N); lap = np.roll(I_, 1, 0) - 2 * I_ + np.roll(I_, -1, 0)
            Lnu = mu * dt * N * N * lap - mu * dt * KW * KW * I_
            Lu, Lv = Lu + Lnu, Lv + Lnu
        LZ = np.zeros((4 * N, Z.shape[1]))
        for b, Lb in enumerate((Lu, Lu, Lv, Lv)):
            LZ[b * N:(b + 1) * N] = np.matmul(Lb, Z[b * N:(b + 1) * N])
        S = 0.5 * (np.sqrt(Ma) + np.sqrt(Mb)); sb = np.sqrt(Mb)
        My = 2 * np.matmul(Z.T * (S * S)[None, :], Z) - np.matmul(Z.T, LZ)
        yy = np.linalg.solve(My, 2 * np.matmul(Z.T * S[None, :], g)); gh = 2 * S * np.matmul(Z, yy) - g
        G2 = np.matmul(Z.T * (sb * sb)[None, :], Z)
        g = np.matmul(sb[:, None] * Z, np.linalg.solve(G2, np.matmul(Z.T * sb[None, :], gh)))
    _, _, Mf = M(a_cells + nrun * C)
    return g / np.sqrt(Mf), np.abs(np.matmul(D, g / np.sqrt(Mf))).max()
def restrict(x, N):
    """N の解 x（4 ブロック）を、N/2 の格子へ：u は面の点値の間引き、v は 2 セルの平均。"""
    n = N // 2; out = []
    for b in range(4):
        blk = x[b * N:(b + 1) * N]
        out.append(blk[0::2] if b < 2 else 0.5 * (blk[0::2] + blk[1::2]))
    return np.concatenate(out)
def norms(xc, xf_r, N, aphys, rho):
    """粗い N の解 xc と、細かい解の restrict xf_r の差の、(a) L∞、(b) 縁から ±3 セルの局所の L2（細かい解の RMS で割る）、(c) 全体の L2（√N で規格化）。"""
    d = xc - xf_r
    sh = aphys * N + N / 4                                           # 終わりの帯の位置（t_end ＝ 1/4：N/4 セル動く）
    i = np.arange(N, dtype=float); pos = {0: i, 1: i, 2: i + 0.5, 3: i + 0.5}
    mask = np.zeros(4 * N, bool)
    for b in range(4):
        p = pos[b] if b < 2 else pos[b]
        for e in (N / 8 + sh, 3 * N / 8 + sh):
            for w in (-N, 0.0, N):
                mask[b * N:(b + 1) * N] |= (np.abs(p - (e + w)) <= 3.0 + 1e-12)
    linf = np.abs(d).max()
    loc = np.linalg.norm(d[mask]) / max(np.linalg.norm(xf_r[mask]), 1e-300)
    glob = np.linalg.norm(d) / np.sqrt(N)
    return linf, loc, glob
if __name__ == "__main__":
    mode, phi, nstep, rho = sys.argv[1], eval(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
    ic = sys.argv[6] if len(sys.argv) > 6 else 'S'; mu = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
    Ns = [int(x) for x in sys.argv[5].split(",")]
    aphys = phi / 16.0; sol = {}
    for N in Ns:
        sol[N], res = march(N, rho, aphys, nstep, mode, ic=ic, mu=mu)
        print("mode %s phi %.3f rho %g nstep %d ic %s mu %g N=%d：拘束の残差 %.2e" % (mode, phi, rho, nstep, ic, mu, N, res), flush=True)
    d = {}
    for N in Ns[:-1]:
        d[N] = norms(sol[N], restrict(sol[2 * N], 2 * N), N, aphys, rho)
        print("   N=%d vs %d：L∞ %.3e 局所 L2 %.3e 全体 L2 %.3e" % (N, 2 * N, *d[N]), flush=True)
    for N in Ns[:-2]:
        print("   次数 (%d,%d)：L∞ %.2f 局所 L2 %.2f 全体 L2 %.2f" % (N, 2 * N, *[math.log2(d[N][q] / d[2 * N][q]) for q in range(3)]), flush=True)
