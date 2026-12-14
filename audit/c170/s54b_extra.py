"""定理 190-1・系 190-3・190-4・補題 190-2 の追加の確かめ。"""
import math, numpy as np
import s54_gamma190 as G
# (1) 後ろの縁：左が軽い（上流）・右が重い。γ は前の縁の符号違いか
def gamma_back(xs, kind, c, dt=1e-5):
    nodes = list(range(int(math.floor(xs)) - 4, int(math.floor(xs)) + 6)); RH, RL, U = G.RH, G.RL, G.U
    def rho_swap(xs_):
        pass
    # 密度を入れ替える：G の積分は x < xs で RH。後ろの縁では、x < xs で RL・x ≥ xs で RH
    saved = (G.RH, G.RL); G.RH, G.RL = RL, RH
    X = lambda t: xs + U * t
    def S(t):
        mu, xi = G.masses(xs + U * t, kind, nodes); return np.sum(mu * (xi - X(t)) ** 2)
    S2p = (S(dt) - S(-dt)) / (2 * dt)
    yu, yd = (nodes[0] - 0.5) - xs, (nodes[-1] + 0.5) - xs
    Fu, Fd = RL * U, RH * U
    gam = 0.5 * S2p - 0.5 * (Fu * yu ** 2 - Fd * yd ** 2) + c * (Fu - Fd)
    G.RH, G.RL = saved
    return gam
print("== 後ろの縁（左が軽い）：γ ÷ ((ρ_h−ρ_l)UΔ²) と、前の縁の同じ θ の値の和（符号違いなら 0）")
for kind in ("exact", "hat", "b2"):
    for c, nm in ((1 / 8, "2 点"), (1 / 24, "4 次")):
        row = []
        for th in (0.1, 0.3, 0.5, 0.7, 0.9):
            xs = 9.5 + th
            f = G.gamma(xs, kind, c)[0] / ((G.RH - G.RL) * G.U); b = gamma_back(xs, kind, c) / ((G.RH - G.RL) * G.U)
            row.append((f, b))
        print("  %-5s %s：前 %s | 後 %s | 前＋後 %s" % (kind, nm, " ".join("%+.4f" % r[0] for r in row), " ".join("%+.4f" % r[1] for r in row), " ".join("%+.1e" % (r[0] + r[1]) for r in row)))
# (2) 平均（θ を 400 点・端を含めて台形）：系 190-4 の平均の式 c − 1/24
print("== 前の縁の γ の、θ についての平均（400 点）÷ ((ρ_h−ρ_l)UΔ²)：式 c − 1/24 と比べる")
for kind in ("exact", "hat", "b2"):
    for c, nm in ((1 / 8, "2 点"), (1 / 24, "4 次")):
        th = np.linspace(0.0005, 0.9995, 400); v = np.array([G.gamma(9.5 + t, kind, c)[0] / ((G.RH - G.RL) * G.U) for t in th])
        print("  %-5s %s：平均 %+.5f（式 %+.5f）" % (kind, nm, v.mean(), c - 1 / 24))
# (3) 補題 190-2 の構成：ランダムな y・q（1ᵀq ＝ 0）から Ỹ を作り、4 つの条件と sym(Ỹ) の固有値
print("== 補題 190-2 の構成（190.3）：Ỹ ＝ α ŷŷᵀ ＋ q̂⊥ŷᵀ − ŷq̂⊥ᵀ")
rng = np.random.default_rng(1)
for w in (4, 6, 9):
    y = np.sort(rng.normal(size=w)); q = rng.normal(size=w); q -= q.mean()
    one = np.ones(w); yb = y - y.mean(); nrm = np.linalg.norm(yb); yh = yb / nrm
    qh = q / nrm; alpha = yh @ qh; qperp = qh - alpha * yh
    Yt = alpha * np.outer(yh, yh) + np.outer(qperp, yh) - np.outer(yh, qperp)
    gamma_ = y @ q
    print("  w=%d：γ＝yᵀq ＝ %+.3f、α ＝ %+.3f（γ/‖y−ȳ‖² ＝ %+.3f）| ‖Ỹ1‖ ＝ %.1e、‖1ᵀỸ‖ ＝ %.1e、‖Ỹy − q‖ ＝ %.1e、sym(Ỹ) の最大固有値 ＝ %+.3e（α と同じ符号の向き）、sym(Ỹ) ＝ α ŷŷᵀ との差 ＝ %.1e" % (
        w, gamma_, alpha, gamma_ / nrm ** 2, np.linalg.norm(Yt @ one), np.linalg.norm(one @ Yt), np.linalg.norm(Yt @ y - q), np.linalg.eigvalsh(0.5 * (Yt + Yt.T)).max(), np.abs(0.5 * (Yt + Yt.T) - alpha * np.outer(yh, yh)).max()))
print("  必要の側（代数）：Ỹ y ＝ q かつ sym(Ỹ) ⪯ 0 ならば yᵀỸy ＝ yᵀq ＝ γ ≤ 0（sym(Ỹ) の 2 次形式の値）：γ > 0 の組で Ỹ は存在しない（どの Ỹ でも yᵀsym(Ỹ)y ＝ γ）。")
