"""S-ζ2（#640 問 ζ：模型 A）：位置の誤差 ε（波数 θ/h）から、界面の近くの速度 δu への移り。曲率の作り方（2 階の微分の記号 κ₂(θ)/h²）ごと。
方式の名：比較の模型（線形化した毛細波・1 つのフーリエ成分：η̈ + 2ν_hκ̃η̇ + (σ/ρ)k_eff·κ̂ η = 0）。曲率＝高さ関数の 2 階の微分の記号：CCD の D₂（ライブラリ）・Padé 4/6 次（Lele）・2 次の中心・面の対 T₆。厳密 θ²。
k_eff（ポテンシャル流の Dirichlet-to-Neumann）は θ/h（厳密）に置く：曲率の作り方だけを替える。B の見積もり δu ~ ε√(σk³/ρ)・h^{p−3/2}（粘性なし）、粘性つき：過減衰の下で ε σ k/(2ρν)・h^{p−1}。"""
import sys, numpy as np
sys.path.insert(0, '../..')
th = np.array([np.pi / 8, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi]); c = np.cos(th); s = np.sin(th); q = 2 * c ** 2 + 20 * c + 23
k1 = 9 * s * (c + 4) / q; kccd = 3 * (1 - c) * (19 + 11 * c) / q
T6 = 15 / 8 - 7 / 16 * k1 / np.tan(th / 2) - kccd / 32; ks6 = (2 * np.sin(th / 2) * T6) ** 2
T4 = 1 + kccd / 24; ks4 = (2 * np.sin(th / 2) * T4) ** 2
lele6 = (2 * 12 / 11 * (1 - c) + 0.5 * 3 / 11 * (1 - np.cos(2 * th))) / (1 + 4 / 11 * c); lele4 = 2 * 6 / 5 * (1 - c) / (1 + 0.2 * c); central = 2 - 2 * c
S = {"厳密 θ²": th ** 2, "CCD D₂": kccd, "Padé6 D₂": lele6, "Padé4 D₂": lele4, "面の対 T₆（ĝ²）": ks6, "面の対 T₄": ks4, "2 次の中心": central}
print("θ =", np.round(th, 3))
print("〔曲率の記号 κ̂(θ)（h⁻² 倍）〕"); [print("  %-16s" % k, np.round(v, 4)) for k, v in S.items()]
print("〔振動数・速度への移りの因子 √(θ κ̂)/θ^{3/2} = √(κ̂/θ²)（厳密 = 1：δu ∝ ε ω_h）〕")
for k, v in S.items(): print("  %-16s" % k, np.round(np.sqrt(v / th ** 2), 4))
print("〔曲率の誤差の因子 κ̂/θ²（位置の誤差 ε が 曲率の誤差 −ε k² κ̂/θ² に）〕：θ = π で CCD %.3f・Padé6 %.3f・2 次の中心 %.3f" % (kccd[-1] / np.pi ** 2, lele6[-1] / np.pi ** 2, central[-1] / np.pi ** 2))
print("  ⇒ 速度の移りは、2 次の中心に比べ、格子の尺度（θ = π）で CCD が %.2f 倍（√(9.6/4)）・Padé6 が %.2f 倍" % (np.sqrt(kccd[-1] / central[-1]), np.sqrt(lele6[-1] / central[-1])))
# 時間積分：η̈ + 2γη̇ + ω₀²η = 0（η(0) = ε, η̇(0) = 0）：u_max = max|η̇|。h = 2^{-j}、ε = h^p、σ/ρ = 1、θ = π/2（格子の尺度の成分）。κ̂ は CCD（θ = π/2）
def umax(h, p, nu, kappa, theta):
    k = theta / h; w02 = k * kappa / h ** 2 * 1.0; gam = nu * kappa / h ** 2           # 曲率の記号と粘性の記号は同じ κ̂/h²
    eps = h ** p
    # 解析解（過減衰・不足減衰とも）：η̇(t) = −ε ω₀²/(Ω) e^{−γt} sinh(Ωt)（Ω² = γ² − ω₀²、複素でも）
    t = np.linspace(0, 40 / max(gam, np.sqrt(w02)), 400001); Om = np.sqrt(complex(gam ** 2 - w02))
    ed = (-eps * w02 * np.exp(-gam * t) * np.sinh(Om * t) / Om).real
    return np.abs(ed).max()
kap_pi2 = kccd[2]; theta = th[2]
print("〔格子 h = 2^{-j} での δu の傾き（θ = π/2・CCD の曲率・σ/ρ = 1）〕")
for p in (3, 4):
    for nu, lab in ((0.0, "粘性なし"), (1.0, "ν = 1（過減衰の側へ）"), (1e-3, "ν = 1e-3")):
        hs = np.array([2.0 ** (-j) for j in range(5, 12)]); us = np.array([umax(h, p, nu, kap_pi2, theta) for h in hs])
        sl = np.polyfit(np.log(hs), np.log(us), 1)[0]; sl_last = np.log(us[-1] / us[-3]) / np.log(hs[-1] / hs[-3])
        print("  p = %d・%s：傾き 全体 %.3f・細かい側 %.3f（予想：粘性なし p − 3/2 = %.2f／過減衰 p − 1 = %d）" % (p, lab, sl, sl_last, p - 1.5, p - 1))
l_cv = 1.0 * 1.0 ** 2 / 1.0
print("毛細・粘性の長さ ℓ = ρν²/σ：ν = 1・σ = ρ = 1 で 1：h ≪ ℓ で、格子の尺度の波は過減衰（γ > ω₀ ⇔ h < ν²κ̂/(θ)）：θ = π/2・CCD で h < %.3f" % (kap_pi2 / theta))
