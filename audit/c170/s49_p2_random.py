"""順 186（形 P2：面の値 ＝ (1−β)×上流 ＋ β×下流）の補題 186-1（ノルム）・186-2（一意性）・186.4（保存）の、独立の数での確かめ。
s44_wp_random.py と同じ作り（環・乱数の流束と質量・乱数の拘束・圧力のセルごとの乱数の区切り・RK4・重ね合わせ）。式：
  m_i u_i' = F_in,i (1−β)(c_{i−1} − u_i) + F_i β (u_i − c_{i+1}) − π_i、c は面ごとの流束の重みの時間平均（面 f の上流の値の平均 cL_f・下流の値の平均 cR_f）。
  制御体積 i の入る面は f = i−1（上流の平均 cL_{i−1}）、出る面は f = i（下流の平均 cR_i）。
引数：β 列・seed の範囲。"""
import sys
import numpy as np
import s44_wp_random as W

def solve(P, beta, u0, sub=100):
    n, kc, D, br = P["n"], P["kc"], P["D"], P["br"]; grid = P["grid"]; Ffun, mfun = P["Ffun"], P["mfun"]
    cols = [(c, l) for c in range(kc) for l in range(len(br[c]) - 1)]
    npar = len(cols); nc = 2 * n + npar; ncol = 1 + nc
    S = n + npar + 2 * n
    Y = np.zeros((S, ncol)); Y[:n, 0] = P["m0"] * u0
    th_f = np.linspace(0, 1, 20001)
    Phi = np.array([np.trapezoid(Ffun(f, th_f), th_f) for f in range(n)])        # 面 f（制御体積 f → f+1）の重み
    def rhs(t, Y):
        m = np.array([mfun(i, t) for i in range(n)]); F = np.array([Ffun(i, t) for i in range(n)]); Fin = np.roll(F, 1)
        q = Y[:n]; u = q / m[:, None]
        dq = (-(Fin * (1 - beta) + F * (-beta)) )[:, None] * 0  # placeholder（下で書く）
        # m u' = Fin(1-β)(cL_{i-1} - u) + F β (u - cR_i) - π ；q' = m' u + m u' = (Fin - F) u + m u'
        dq = (Fin - F)[:, None] * u + (-(Fin * (1 - beta))[:, None] * u + (F * beta)[:, None] * u)
        for i in range(n):
            dq[i, 1 + (i - 1) % n] += Fin[i] * (1 - beta)        # cL_{i-1}（未知列 1 + f、f = i−1）
            dq[i, 1 + n + i] -= F[i] * beta                      # cR_i（未知列 1 + n + f、f = i）
        for k, (c, l) in enumerate(cols):
            if br[c][l] - 1e-12 <= t < br[c][l + 1] - 1e-12: dq[:, 1 + 2 * n + k] -= D[c]
        dY = np.zeros_like(Y); dY[:n] = dq
        for k, (c, l) in enumerate(cols):
            dY[n + k] = (D[c][:, None] * u).sum(axis=0) if br[c][l] - 1e-12 <= t < br[c][l + 1] - 1e-12 else 0.0
        dY[n + npar:n + npar + n] = F[:, None] * u                # zL_f = ∫ F_f u_f
        dY[n + npar + n:] = F[:, None] * np.roll(u, -1, axis=0)  # zR_f = ∫ F_f u_{f+1}
        return dY
    h = 1.0 / grid / sub
    for s in range(grid):
        for r in range(sub):
            tt = s / grid + r * h
            k1 = rhs(tt, Y); k2 = rhs(tt + h / 2, Y + h / 2 * k1); k3 = rhs(tt + h / 2, Y + h / 2 * k2); k4 = rhs(tt + h, Y + h * k3)
            Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    A = np.zeros((npar + 2 * n, nc)); b = np.zeros(npar + 2 * n)
    A[:npar] = Y[n:n + npar, 1:]; b[:npar] = Y[n:n + npar, 0]
    # cL_f = zL_f/Φ_f、cR_f = zR_f/Φ_f
    A[npar:npar + n] = np.eye(n, nc) - Y[n + npar:n + npar + n, 1:] / Phi[:, None]; b[npar:npar + n] = -(Y[n + npar:n + npar + n, 0] / Phi)
    E2 = np.zeros((n, nc)); E2[:, n:2 * n] = np.eye(n)
    A[npar + n:] = E2 - Y[n + npar + n:, 1:] / Phi[:, None]; b[npar + n:] = -(Y[n + npar + n:, 0] / Phi)
    return A, b, Y, cols, npar, Phi

def run(seed, beta, **kw):
    P = W.build(seed, **kw); n = P["n"]
    u0 = np.random.default_rng(seed + 1000).normal(size=n)
    A, b, Y, cols, npar, Phi = solve(P, beta, u0)
    x, _, rk, _ = np.linalg.lstsq(A, -b, rcond=1e-11)
    resid = np.linalg.norm(A @ x + b) / max(1.0, np.linalg.norm(b))
    yc = Y[:, 0] + Y[:, 1:] @ x
    q1 = yc[:n]; m1 = np.array([P["mfun"](i, 1.0) for i in range(n)]); m0 = P["m0"]; u1 = q1 / m1
    E0 = 0.5 * np.sum(m0 * u0 ** 2); E1 = 0.5 * np.sum(m1 * u1 ** 2)
    # 予測：ΔE = −(½−β)Σ_f[∫F u_L² + ∫F u_R²] + (1−2β)Σ_f F̄ cL cR — ∫F u² は、状態に足していないので、c から：ここでは不等式 ΔE ≤ −(½−β)Σ F̄ (cL−cR)² を見る
    cL = x[:n]; cR = x[n:2 * n]
    bound = -(0.5 - beta) * np.sum(Phi * (cL - cR) ** 2)
    A1, b1, Y1, *_ = solve(P, beta, np.ones(n)); x1 = np.linalg.lstsq(A1, -b1, rcond=1e-11)[0]
    unif = np.max(np.abs((Y1[:n, 0] + Y1[:n, 1:] @ x1) / m1 - 1.0))
    return dict(rank=rk, nc=A.shape[1], resid=resid, dE=E1 - E0, E0=E0, bound=bound, mom=abs(np.sum(q1) - np.sum(m0 * u0)) / np.sum(np.abs(m0 * u0)), unif=unif, mratio=float(np.max(m1 / m0)))

if __name__ == "__main__":
    betas = [float(x) for x in sys.argv[1].split(",")]; s0, s1 = int(sys.argv[2]), int(sys.argv[3])
    for beta in betas:
        rs = [run(s, beta) for s in range(s0, s1)]
        dEr = [r["dE"] / r["E0"] for r in rs]
        viol = [(r["dE"] - r["bound"]) / r["E0"] for r in rs]          # (ΔE − 境界)/E0 ≤ 0 なら補題の通り
        print("β=%.2f（%d 組）：ΔE/E の最大 %+.3e（最小 %+.3f）、(ΔE − 境界)/E0 の最大 %+.2e（≤ 0 なら補題の通り。RK4 の積分の誤差の床 ≈ 1e-5〔sub=100：刻みを 2 倍に細かくすると 1/4〕）、増えた組 %d、式の残りの最大 %.1e、階数の不足の最大 %d、運動量の最大 %.1e、一様−1 の最大 %.1e、質量比 %.0f〜%.0f" % (
            beta, len(rs), max(dEr), min(dEr), max(viol), sum(1 for e in dEr if e > 1e-4), max(r["resid"] for r in rs), max(r["nc"] - r["rank"] for r in rs), max(r["mom"] for r in rs), max(r["unif"] for r in rs), min(r["mratio"] for r in rs), max(r["mratio"] for r in rs)), flush=True)
