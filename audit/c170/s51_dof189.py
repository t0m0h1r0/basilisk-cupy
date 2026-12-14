"""D の順 189（#482 7683593949）の確かめ：(a)(d) u_f ＝ u(x_f) ＋ d_f u_x ＋ O(Δ²)・d_f ＝ (Δ/4)(ρ̄_R − ρ̄_L)/(ρ̄_R + ρ̄_L)、189.4 の β の式。C の s50_map の道具を使い、模型の質量の定義（セルの質量・面の質量 ＝ 両隣の平均）から。"""
import math, numpy as np
import s50_map as M
def cell_rho(N, rho, a):
    h = 1.0 / N; xc0 = np.arange(N) * h
    num, den = M.rho_int(xc0, xc0 + h, lambda x: x, rho, 1 / 8 + a, 3 / 8 + a)   # den ＝ ∫ρ（セル）
    return den / h                                                            # ρ̄_c ＝ セルの質量 ÷ 体積
def d189(N, rho, a):
    """面 i（x_i ＝ i h、左のセル i−1・右のセル i）の u_f ＝ [ρ̄_L ⟨ψ⟩_{左のセルの右半分} ＋ ρ̄_R ⟨ψ⟩_{右のセルの左半分}] ÷ (ρ̄_L ＋ ρ̄_R)。"""
    h = 1.0 / N; xf = np.arange(N) * h; rb = cell_rho(N, rho, a)
    rL = np.roll(rb, 1); rR = rb
    aL = (M.Psi(xf) - M.Psi(xf - h / 2)) / (h / 2); aR = (M.Psi(xf + h / 2) - M.Psi(xf)) / (h / 2)
    uf = (rL * aL + rR * aR) / (rL + rR)
    d = (h / 4) * (rR - rL) / (rR + rL)
    return uf, d, xf
def dpsi(x): return 2 * math.pi * np.cos(2 * math.pi * x) - 0.3 * 4 * math.pi * np.sin(4 * math.pi * x)
if __name__ == "__main__":
    print("== (a)(d)：u_f − u(x_f) − d_f u_x の最大（O(Δ²) か）と、d_f の最大 ÷ ((r−1)/(r+1) Δ/4)")
    for rho in (10.0, 1000.0):
        for phi in (0.0, 1 / 3, 2 / 3):
            a = phi / 16.0; rows = []
            for N in (16, 32, 64, 128, 256):
                uf, d, xf = d189(N, rho, a)
                rem = np.abs(uf - M.psi(xf) - d * dpsi(xf)).max(); raw = np.abs(uf - M.psi(xf)).max()
                rows.append((N, rem, raw, np.abs(d).max() / ((rho - 1) / (rho + 1) * (1.0 / N) / 4)))
            ps = [math.log2(rows[i][1] / rows[i + 1][1]) for i in range(4)]
            print("ρ=%g φ=%.2f：残り" % (rho, phi), " ".join("N=%d %.2e" % (r[0], r[1]) for r in rows), "| 残りの次数", " ".join("%.2f" % p for p in ps), "| 全体の差 u_f−u の最大", " ".join("%.2e" % r[2] for r in rows), "| max|d|/((r−1)/(r+1)Δ/4)", "%.2f" % rows[-1][3])
    print("== 189.4：β ＝ (Δ/2 − d_L)/(Δ + d_R − d_L)（DOF の位置 x_f + d_f の間の線形補間の重み）。帯の前の縁・後ろの縁の面で")
    for rho in (10.0, 1000.0):
        N = 128; h = 1.0 / N; a = 0.0
        uf, d, xf = d189(N, rho, a)
        beta = (h / 2 - d) / (h + np.roll(d, -1) - d)         # 面 i（DOF i と DOF i+1 の間）
        print("ρ=%g：β の最大 %.3f（位置 x≈%.3f）、最小 %.3f（位置 x≈%.3f）、β>½ の面 %d 個、<½ の面 %d 個；帯の前の縁（x≈%.3f）付近の β：%s；後ろの縁（x≈%.3f）付近：%s" % (
            rho, beta.max(), xf[beta.argmax()], beta.min(), xf[beta.argmin()], int((beta > 0.5 + 1e-12).sum()), int((beta < 0.5 - 1e-12).sum()),
            3 / 8 + a, np.round(beta[int(round((3 / 8 + a) * N)) - 2:int(round((3 / 8 + a) * N)) + 3], 3), 1 / 8 + a, np.round(beta[int(round((1 / 8 + a) * N)) - 2:int(round((1 / 8 + a) * N)) + 3], 3)))
