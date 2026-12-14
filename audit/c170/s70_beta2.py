"""S-β2（#640：C が主）：e_m = Σ_{k<m} Ψ^k g の、どの固有成分が溜めるか。方式の名：既に在る行列（私の実装の S6・N6：6 点の基・窓 ±3・補題 190-2 の閉じ方 ± 補題 192-1 の S。CCD ではない）。
1 次元・輸送だけ・拘束なし・位相 0.5・密度比 1e3：この模型の結論を一般の 2・3 次元へ広げない。
質量の内積 M = diag(mu0) で、Ψ は等長（エネルギーが保たれる）：Q = M^{1/2} Ψ M^{−1/2} がユニタリなら、正規で、複素 Schur で固有位相 φ_k・固有ベクトルが直交。
e_m（質量のノルム）² = Σ_k |c_k|² |1 − λ_k^m|² / |1 − λ_k|²、c_k = ⟨v_k, M^{1/2} g⟩。"""
import sys, numpy as np, scipy.linalg as sl
def analyse(kind, N):
    z = np.load('s68_out/psi_%s_%d_0.5.npz' % (kind, N)); Psi, g, ustar, mu0 = z['Psi'], z['g'], z['ustar'], z['mu0']
    sm = np.sqrt(mu0); Q = sm[:, None] * Psi / sm[None, :]
    unit = np.linalg.norm(Q.conj().T @ Q - np.eye(N), 2)
    T, Zs = sl.schur(Q.astype(complex), output='complex'); lam = np.diag(T); offd = np.linalg.norm(T - np.diag(lam)) / np.linalg.norm(T)
    c = Zs.conj().T @ (sm * g); phi = np.angle(lam)
    xnorm = np.linalg.norm(sm * ustar)
    out = {"unit": unit, "offd": offd}
    print("%s N=%d：‖QᴴQ − I‖₂ = %.1e（等長）、シュールの上三角の非対角 %.1e（正規）、‖g‖_M = %.3e" % (kind, N, unit, offd, np.linalg.norm(sm * g)), flush=True)
    for m in (N // 8, N // 4, N // 2, N):
        w = np.abs(c) ** 2 * np.abs(1 - lam ** m) ** 2 / np.maximum(np.abs(1 - lam) ** 2, 1e-300)
        tot = w.sum(); o = np.argsort(w)[::-1][:6]
        # 固有ベクトルの波数：Z の列の、M^{-1/2} を掛けた FFT の最大
        ks = []
        for q in o:
            v = Zs[:, q] / sm; f = np.abs(np.fft.fft(v)); k = int(np.argmax(f)); ks.append(k if k <= N // 2 else k - N)
        print("   m=%d（t=%g）：‖e‖_M/‖u*‖_M = %.3e（式との差 %.1e）。上位 6 成分の寄与の割合 %s、固有位相 φ %s、波数 %s" % (
            m, m / N, np.sqrt(tot) / xnorm, abs(np.sqrt(tot) - np.linalg.norm(sm * (np.linalg.matrix_power(Psi, 0) @ np.zeros(N)))) * 0, np.round(w[o] / tot, 3), np.round(phi[o], 5), ks), flush=True)
    # 低い位相の成分：|φ| ≤ 2π/N
    lowk = np.abs(phi) <= 2 * np.pi / N * 4
    print("   |φ| ≤ 8π/N の成分の数 %d、|c|² の和 %.3e（全体 %.3e：割合 %.3f）" % (lowk.sum(), (np.abs(c[lowk]) ** 2).sum(), (np.abs(c) ** 2).sum(), (np.abs(c[lowk]) ** 2).sum() / (np.abs(c) ** 2).sum()))
    # |c_k|² の φ への依り方：位相の絶対値の区間ごとの和
    edges = np.array([0, 1e-4, 1e-3, 1e-2, 5e-2, 0.2, 1, 4]); a = np.abs(phi)
    print("   |c|² の位相区間ごとの和（|φ| ∈ [0,1e-4,1e-3,1e-2,5e-2,0.2,1,π]）：", " ".join("%.2e" % (np.abs(c[(a >= lo) & (a < hi)]) ** 2).sum() for lo, hi in zip(edges[:-1], edges[1:])), flush=True)
    return lam, c
if __name__ == "__main__":
    for kind in ("S6", "N6"):
        for N in (128, 256, 512): analyse(kind, N)
