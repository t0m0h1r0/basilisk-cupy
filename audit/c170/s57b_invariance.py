"""定理 191-1 の確かめ：別の閉じ方（乱数の歪対称の Δ を、1 と y に直交する射影の中で足す：sym(K)・H3・運動量は同じ）で、m₀・m₁・m₂ が（瞬間に）同じか。m₃ は替わるはず。m₁(t) ＝ −(ρ_h−ρ_l)U h³ c₃(θ)、c₃(θ) ＝ Σ_i B₂((x−x_i)/h) ((x_i−x)/h)³。"""
import math, sys
import numpy as np
import s55_dist as D
D.RHO_H = 1000.0
N = 64; m = D.Model(N, 0.5, "4pt", wwin=3.0); h = m.h; sc = (D.RHO_H - 1) * D.U
def b2(z): return float(D.b2(np.array(z)))
def c3(theta_cells):
    # 縁 x が、最も近い節点から theta_cells（セル単位）だけ離れている時：Σ_i B₂(x_i − x) (x_i − x)^3 / h^3
    s = 0.0
    for k in range(-3, 4):
        z = k - theta_cells; s += b2(z) * z ** 3
    return s
def mom(t, edge, delta, scale):
    m.rand_delta = delta; m.delta_scale = scale
    K, mu, dmu, mex, info, Kb = m.K(t, diag=True)
    xe = m.edges(t)[edge]; W, d = m.window(xe); yc = d / h
    out = []
    for kk in (0, 1, 2, 3):
        tau = (K @ yc ** 2)[W] - (0.5 * dmu * yc ** 2 - 2 * D.U / h * mu * yc)[W]
        out.append((yc[W] ** kk * tau).sum() / sc)
    Ks = 0.5 * (K + K.T)
    return out, np.abs(Ks).max() / sc, np.abs(((K + 0.5 * np.diag(dmu)).sum(axis=0))).max() / sc, np.abs((K @ np.ones(N) - 0.5 * dmu)[W]).max() / sc
print("前の縁・後ろの縁・5 つの時刻：閉じ方 A（C の構成）と 閉じ方 B（A に乱数の Δ ＝ 0.5 × P_⊥ S P_⊥ を足した物）の m₀・m₁・m₂・m₃（÷(ρ_h−ρ_l)U）：")
for edge in (1, 0):
    for t in (0.2 * h, 0.35 * h, 0.5 * h, 0.7 * h, 0.9 * h):
        a, sa, ca, ha = mom(t, edge, None, 0.0); b, sb, cb, hb = mom(t, edge, 7, 0.5)
        # 縁の位置（最も近い節点からの距離：セル単位）
        xe = m.edges(t)[edge]; pos = (xe / h) % 1.0; th = pos if pos <= 0.5 else pos - 1.0
        print("%s t=%.2fh θ=%+.3f：m₀ A %+.1e B %+.1e | m₁ A %+.5f B %+.5f（式 −c₃(θ)＝%+.5f）| m₂ A %+.5f B %+.5f | m₃ A %+.5f B %+.5f | B：sym %.1e 列和 %.1e H3 %.1e" % (
            "前" if edge else "後", t / h, th, a[0], b[0], a[1], b[1], (-c3(th) if edge else c3(th)), a[2], b[2], a[3], b[3], sb, cb, hb))
print("== 基の分散の式：4 点の中心の差分の記号 k̃h ＝ (4/3) sin θ − (1/6) sin 2θ の展開：θ − c θ^5：c ＝ ?")
th = np.array([0.05, 0.1, 0.2]); kt = 4 / 3 * np.sin(th) - np.sin(2 * th) / 6
print("  (θ − k̃h)/θ^5：", np.round((th - kt) / th ** 5, 6), "（1/30 ＝ %.6f）" % (1 / 30))
