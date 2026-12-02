"""#482 順 11（同じ精度での費用の模型）の表の計算。算術だけ（予測は無い）。式は design/482_11_cost_model.md の 1 節。

誤差の式（確かめ済みの記録から。design/268_g1_wall_closure.md の 8.2 節の V4：粘着壁・1 モードの定常の Stokes、速度の最大の誤差）
  2 次の対：    E₂(N) = 9.081e-5 × (256 / N)^1.96
  6 次の対：    E_h(N) = 8.951e-8 × (256 / N)^3.94          （陽的な 6 次の対。端 3 次・全体 4 次）
費用の式  1 ステップ・1 格子点の仕事の比 R（高次 ÷ 2 次）を変数にする。次元 d。
  (i)  時間刻みが CFL で決まる（Δt ∝ h）：        費用の比 = R × (N_h / N₂)^(d+1)
  (ii) 時間刻みが時間の誤差の目標で決まる（同じ Δt）：費用の比 = R × (N_h / N₂)^d
"""

import math

E2, P2, EH, PH = 9.081e-5, 1.96, 8.951e-8, 3.94


def n_of(eps, e0, p):
    return 256.0 * (e0 / eps) ** (1.0 / p)


def main():
    print("| 誤差の目標 | N₂ | N_h | N₂/N_h | 損益の分かれる R：(i) 2 次元・3 次元 | (ii) 2 次元・3 次元 |")
    print("| --- | --- | --- | --- | --- | --- |")
    for eps in (1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6):
        n2, nh = n_of(eps, E2, P2), n_of(eps, EH, PH)
        q = n2 / nh
        note = "（N_h が 16 未満：端の閉じ方が置けない。式の範囲の外）" if nh < 16 else ""
        print("| %.0e | %.0f | %.0f | %.2f | %.1f・%.1f | %.1f・%.1f | %s" % (eps, n2, nh, q, q ** 3, q ** 4, q ** 2, q ** 3, note))
    for R in (3.0, 6.0, 13.0, 20.0):
        # break-even accuracy: R = (N2/Nh)^m, solve for eps
        out = []
        for m in (3, 4, 2):
            # N2/Nh = (E2/eps)^(1/P2) / (EH/eps)^(1/PH) = E2^(1/P2) EH^(-1/PH) eps^(1/PH - 1/P2)
            lhs = R ** (1.0 / m)
            eps = (lhs / (E2 ** (1 / P2) * EH ** (-1 / PH))) ** (1.0 / (1 / PH - 1 / P2))
            out.append((eps, n_of(eps, E2, P2), n_of(eps, EH, PH)))
        print("R = %4.1f：損益の分かれる誤差（N₂・N_h）  (i) 2 次元 %.1e（%.0f・%.0f）、(i) 3 次元 %.1e（%.0f・%.0f）、(ii) 2 次元 %.1e（%.0f・%.0f）" % (
            R, *out[0], *out[1], *out[2]))


if __name__ == "__main__":
    main()
