"""S-β1（#640：C が主）：既に在る行列（順 192 の S6・N6：s64_fast6 の C の実装。6 点の基・窓 ±3・補題 190-2 の閉じ方 ＋/− 補題 192-1 の S）で、
1 周期（縁が 1 セル進む時間 h）の写像 Ψ_h と源 g_h を作り、e_m = Σ_{k<m} Ψ_h^k g_h が記録の誤差（s64 の run.json）を再現する事（既知の答えの行）。
方式の名：既に在る行列（C の実装の S6・N6：局所の陽な 6 次の面の値・配った B₂・整合する流束。CCD ではない）。1 次元・輸送だけ・拘束なし：この模型の結論を一般の 2・3 次元へ広げない。
動く枠：縁と一緒に 1 セルずつ戻す。u* ＝ sin 2π x_i（厳密解は、縁の動く枠で止まっている）。Ψ = P Φ(h)（P：u_i ← u_{i+1}）、g = u* − Ψ u*、e_{m+1} = Ψ e_m + g、e_0 = 0。
使い方：python s68_beta1.py <kind S6|N6> <N> <phi> <作業数> → s68_out/psi_<kind>_<N>_<phi>.npz"""
import math, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import numpy as np
from scipy.integrate import solve_ivp
from multiprocessing import Pool
import s64_fast6 as F, s55_dist as D
KIND = {"S6": ("6pt", (3, 4, 5, 6), 3), "N6": ("6pt", (), 3)}
def _model(kind, N, phi):
    D.RHO_H = 1000.0; base, kill, wc = KIND[kind]; return F.Fast6(N, phi, base, kill, wc)
def _times(m, N):
    h = 1.0 / N; ts = [0.0, h]
    for e0 in m.edges(0.0):
        k0 = math.floor(e0 / (0.5 * h)) + 1
        for k in range(k0, k0 + 6):
            t = k * 0.5 * h - e0
            if 0 < t < h - 1e-15: ts.append(t)
    return sorted(set(ts))
def flow(args):
    kind, N, phi, col = args
    m = _model(kind, N, phi); ts = _times(m, N); u = np.zeros(N); u[col] = 1.0
    for a, b in zip(ts[:-1], ts[1:]):
        u = solve_ivp(lambda t, y: m.Ks(t)[0] @ y, (a, b), u, method="Radau", jac=lambda t, y: m.Ks(t)[0], rtol=1e-11, atol=1e-13).y[:, -1]
    return col, np.roll(u, -1)                       # P：u_i ← u_{i+1}
def build(kind, N, phi, nw):
    with Pool(nw) as pool: res = dict(pool.imap_unordered(flow, [(kind, N, phi, c) for c in range(N)], chunksize=2))
    Psi = np.column_stack([res[c] for c in range(N)]); m = _model(kind, N, phi)
    x = np.arange(N) / N; ustar = np.sin(2 * np.pi * x); g = ustar - Psi @ ustar
    mu0 = m.mass(0.0); mu_h = m.mass(1.0 / N)
    return Psi, g, ustar, mu0, np.abs(np.roll(mu_h, -1) - mu0).max()
if __name__ == "__main__":
    kind, N, phi, nw = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4])
    os.makedirs("s68_out", exist_ok=True)
    Psi, g, ustar, mu0, shift_err = build(kind, N, phi, nw)
    np.savez("s68_out/psi_%s_%d_%g.npz" % (kind, N, phi), Psi=Psi, g=g, ustar=ustar, mu0=mu0)
    print(kind, N, phi, "質量の周期性（mass(t+h) − shift(mass(t)) の最大）%.1e" % shift_err, "‖g‖∞ %.3e" % abs(g).max(), "スペクトル半径 %.8f" % abs(np.linalg.eigvals(Psi)).max(), flush=True)
