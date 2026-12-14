"""D 順 192 命題 192-2 の独立の確かめ：流束の形（CCD の D₁ から導いた面の値）＋ 有限の窓（縁の在るセル ±R）の閉じ方で、sym(K) の欠けが 0.455^R で減るか。
配った B₂・整合する流束（s55_dist の dband・dflux）・N = 128・ρ_h = 1000。値は max|sym(K)| ÷ (ρ_h−ρ_l)U（4 つの縁の位置）。対照：6 点の基 R = 3 で 1e-16 台。"""
import sys, numpy as np
import s55_dist as D
D.RHO_H = 1000.0; N = 128; sc = (D.RHO_H - 1.0) * D.U
def symmax(base, R, t):
    m = D.Model(N, 0.5, base, dband=True, dflux=True); m.wcells = R
    K = m.K(t)[0]; return np.abs(0.5 * (K + K.T)).max() / sc
h = 1.0 / N
ts = [0.0301 * h, 0.2801 * h, 0.5301 * h, 0.7801 * h]
print("対照 6 点の基・R=3：", max(symmax("6pt", 3, t) for t in ts))
prev = None
for R in range(3, 19):
    v = max(symmax("ccd", R, t) for t in ts)
    print("CCD 流束の形・窓 ±%2d：max|sym(K)|/((ρh−ρl)U) = %.3e%s" % (R, v, "" if prev is None else "   比 %.3f" % (v / prev)))
    prev = v
