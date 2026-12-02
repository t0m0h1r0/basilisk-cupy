"""#482 順 35（時間とともに変わる質量と、時間積分の整合）の自己点検。1 次元（界面に垂直な向き y）、周期。ソルバーは動かさない。
模型（連続の式）：沿う向きの速度 u(y, t)。界面は一様な法線の速度 V で動く（重い相の板 [a(t), a(t) + 0.5]、a = y0 + V t）。
   (ρ u)_t + (ρ V u)_y = (μ u_y)_y、 ρ_t + (ρ V)_y = 0。 運動エネルギー E = ½∫ρu² は dE/dt = −∫μ u_y² ≤ 0。
離散：セル i = [ih, (i+1)h]。質量 m_i(t) は、板の位置からの厳密な値。1 ステップに面を通る質量 𝓜 も厳密（m′ = m − Δ𝓜 が丸めで成り立つ）。
   粘性は K（セルの中心の間の抵抗の形。対称・半正定値。係数は界面の位置で変わる）。
部品
   T_d：提供側の値の輸送（u′_i = [(m_i − 𝓜_{i+1}) u_i + 𝓜_i u_{i−1}] / m′_i）。
   T_s：√質量の時間平均の輸送（順 17：m′u′ − mu = −Δ(𝓜 ũ)、ũ_i = (√m u + √m′u′)/(√m + √m′)、面の値は両隣の平均）。
   C  ：粘性の段（質量・粘度を 1 つの時刻に凍結）。SDIRK2（γ = 1 − 1/√2、試作と同じ形：硬い極限に正確な形）。
時間の形
   (P) 試作の S1 の写し（`prototypes/mac_v2/s1.py` から、圧力と予測の段を除いた形）：us = T_d u、au = (us − u)/τ、
       U1 = R′(u + γτ au)、k1 = (U1 − u)/(γτ)、U2 = R′(u + (1 − γ)τ k1 + γτ au)。R′ = (M′ + γτK′)⁻¹M′（終わりの時刻の質量・粘度）。
   (S) 分けた鎖：u′ = C_τ(終わりの係数)[T_d u]。
   (G_d) 対称な鎖：C_{τ/2}(始めの係数) → T_d → C_{τ/2}(終わりの係数)。
   (G_s) 同、輸送を T_s に。
読む量
   1 ステップのノルム ‖S_n‖（始めの質量のノルム → 終わりの質量のノルム）の、界面が動く間の最大。積 S_k…S_1 のノルムの最大（k ≤ 200。M_0 → M_k）。
   時間の次数（格子を固定して τ を半分ずつ：隣り合う解の差の比）。運動量の総量の変化。
   段ごとに係数が違う時の SDIRK2：スカラー g′ = −a(t) g（a ≥ 0）で、|g_1/g_0| の上限。硬い極限に正確な形と、b = (½, ½) の形（同じ γ・同じ対角）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) T_d・T_s：運動量の総量が丸め。‖T_d‖ ≤ 1。T_s の特異値が全て 1（エネルギーが丸めで保たれる）。m′ = m − Δ𝓜 が丸め。
    (T2) 凍結した係数の C：K が対称・行の和 0・半正定値。‖C‖_M ≤ 1。b = (½, ½) の形も ‖·‖_M ≤ 1。
    (T3) スカラー：硬い極限に正確な形の sup|g_1/g_0| = (1 − 2γ)/γ = √2（z_1 → ∞、z_2 = 0）。b = (½, ½) の形の sup ≤ 1（格子の探索）。安定関数 R(∞) = 0（両方）。
    (T4) 密度比 1・V = 0（輸送なし）：(P) と (S) が同じ写像で、時間 2 次（[1.8, 2.2]）。
    (T5) 通し（値は出さない）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、1 秒未満）
    (T1) 質量の式の残り 1.1e-16、運動量の総量（列ごと、相対）4.4e-16、‖T_d‖ − 1 の最大 4.4e-16、T_s の特異値の 1 からのずれ 3.4e-13  当たり
    (T2) K：対称、行の和の最大 4.5e-17、最小の固有値 -3.9e-17。凍結した係数の段のノルム：硬い極限に正確な形 1.000000000000、b = (½, ½) の形 1.000000000000  当たり
    (T3) スカラー：硬い極限に正確な形の最大 1.41421（z_1 = 1.0e+08、z_2 = 0.0e+00。式 (1 − 2γ)/γ = 1.41421）、b = (½, ½) の形の最大 1.000000000000、R(∞) = -4.8e-12・-4.8e-12  当たり
    (T4) 密度比 1・V = 0：(P) と (S) の差 2.8e-17、時間の次数 2.01・2.00  当たり
    (T5) 通し（値は出さない）：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり  (T5) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット 21f3f2f より後、実行より前に固定。線は動かさない）
    格子 N = 32、C = Vτ/h = 0.37、200 ステップ。密度比 1・10・1e3 × 粘度比 1・55。
    (A1) (S)・(G_d)・(G_s)：1 ステップのノルムも、積のノルムも、全ての組で 1 + 1e-9 以下。
         根拠（定理 35-1）：輸送は「始めの質量のノルム → 終わりの質量のノルム」で非拡大、凍結した係数の段は、その時刻の質量のノルムで非拡大。ノルムが鎖としてつながる。
    (A2) (P)（試作の S1 の写し）：密度比 1e3 で、1 ステップのノルムの最大が 1.5 以上（粘度比 1・55 の両方）。
         根拠：補正の段が、古い速度 u（古い質量で測った状態）に、新しい質量を掛けて解く。軽い → 重いに変わったセルで、‖u‖ が √(m′/m) 倍に見える。見積もりは √密度比 の数分の 1。
    (A3) (P)：密度比 1 では 1 + 1e-9 以下（質量が動かなければ、ずれは無い）。確からしさは中。
    (A4) 時間の次数（密度比 10、最後の組）：(G_s) は 1.7 以上。(P)・(S)・(G_d) は [0.7, 1.3]（提供側の値の輸送は、格子を固定すると時間 1 次）。
    (A5) 運動量の総量の変化は、全ての形で 1e-10 以下（相対）。
    (A6) 段ごとに係数が違う SDIRK2（g = √M u の変数、粘性だけ）：b = (½, ½) の形は 1 + 1e-10 以下（代数的に安定：M = (γ − ¼)[[1, −1], [−1, 1]] ⪰ 0）。
         硬い極限に正確な形の値は記録（線なし。スカラーの上限は √2：道具の行 T3）。

  2 段目の実行の記録（82ae578 の後。約 3 秒）
    (N) 密度比 1、粘度比 1：1 ステップのノルムの最大／積のノルムの最大 ｜ P 1.000000／1.000000 ｜ S 1.000000／1.000000 ｜ Gd 1.000000／1.000000 ｜ Gs 1.000000／1.000000
    (N) 密度比 1、粘度比 55：1 ステップのノルムの最大／積のノルムの最大 ｜ P 1.000000／1.000000 ｜ S 1.000000／1.000000 ｜ Gd 1.000000／1.000000 ｜ Gs 1.000000／1.000000
    (N) 密度比 10、粘度比 1：1 ステップのノルムの最大／積のノルムの最大 ｜ P 1.000000／1.000000 ｜ S 1.000000／1.000000 ｜ Gd 1.000000／1.000000 ｜ Gs 1.000000／1.000000
    (N) 密度比 10、粘度比 55：1 ステップのノルムの最大／積のノルムの最大 ｜ P 1.000000／1.000000 ｜ S 1.000000／1.000000 ｜ Gd 1.000000／1.000000 ｜ Gs 1.000000／1.000000
    (N) 密度比 1000、粘度比 1：1 ステップのノルムの最大／積のノルムの最大 ｜ P 4.627246／1.000000 ｜ S 1.000000／1.000000 ｜ Gd 1.000000／1.000000 ｜ Gs 1.000000／1.000000
    (N) 密度比 1000、粘度比 55：1 ステップのノルムの最大／積のノルムの最大 ｜ P 1.023050／1.000000 ｜ S 1.000000／1.000000 ｜ Gd 1.000000／1.000000 ｜ Gs 1.000000／1.000000
    (M) 運動量の総量の変化（60 ステップ、相対）の最大：9.9e-14
    (O) 密度比 10、時間の次数（格子を固定、τ を半分ずつ）：P 1.33・1.15 ｜ S 1.20・1.10 ｜ Gd 1.25・1.14 ｜ Gs 1.71・1.50
    (O) 密度比 1000、時間の次数（格子を固定、τ を半分ずつ）：P 1.47・1.16 ｜ S 1.22・1.10 ｜ Gd 1.22・1.12 ｜ Gs 1.58・2.22
    (V) 段ごとに係数が違う SDIRK2（粘性だけ、密度比 1e3・粘度比 55）：硬い極限に正確な形 0.999874、b = (½, ½) の形 0.999937038461 ｜ 粘度を 100 倍：1.007961、0.999632426317
    まとめ：(A1) 当たり  (A2) 外れ  (A3) 当たり  (A4) 外れ  (A5) 当たり  (A6) 当たり
    外れの中身
      (A2) (P) の 1 ステップのノルムは、密度比 1e3 で 4.627（粘度比 1）・1.023（粘度比 55）。1 を超えるが、粘度比 55 では線（1.5）に届かない。積のノルムの最大は、どちらも 1.000000。
      (A4) (G_s) の時間の次数は 1.71・1.50（密度比 10）、1.58・2.22（密度比 1e3）で、2 次と読めない（不規則）。(P)・(S)・(G_d) は 1.10〜1.15（最後の組）。

  3 段目（`--follow`。外れ 2 つの中身の確かめ。新しい関数は無い。見込みは、この記録より後・実行より前に固定）
    (F1) (P) の 1 ステップのノルムの最大を、粘度 μ_h = 0・2e-4・2e-3・2e-2・0.2・2 で（密度比 1e3、粘度比 1）。
         見込み：μ_h = 0 では 1 + 1e-9 以下（代数：粘性が無ければ R′ = I で、U2 = −1.707u + 2.414(0.707u + 0.293us) + 0.293us = us。(P) は T_d に一致する）。走査の最大は 4 以上。
         読み：当たり → (P) の非縮小は、「古い質量で測った状態を、新しい質量の粘性の段に入れる」ことと、粘性の解きの組み合わせから来る（輸送だけ・粘性だけでは出ない）。
    (F2) (G_s) の時間の次数を、密度比 1（係数が時間で変わらない）・V = 1 で。見込み：2 組とも 1.9 以上。
         読み：当たり → (A4) の不規則さは、係数（質量・粘度）が時間について折れること（界面がセルの面・中心を通る時刻）による疑い（必要条件の確かめだけ）。外れ → 輸送と粘性の分け方そのものに原因。
    (F3) (G_s)、密度比 10、τ を 6 段階：次数の列を記録（線なし）。

  3 段目の実行の記録（9b710b3 の後。約 2 秒）
    (F1) (P)、密度比 1e3、粘度比 1：μ_h ごとの、1 ステップのノルムの最大／積のノルムの最大：0：1.000000／1.000000 ｜ 0.0002：1.000000／1.000000 ｜ 0.002：1.464104／1.000000 ｜ 0.02：4.627246／1.000000 ｜ 0.2：6.328759／1.000000 ｜ 2：3.107600／1.000000
    (F2) (G_s)、密度比 1、V = 1：時間の次数 1.99・2.00
    (F3) (G_s)、密度比 10：隣り合う解の差 5.02e-03・1.53e-03・5.42e-04・1.28e-04・4.15e-05・1.10e-05、次数 1.71・1.50・2.08・1.63・1.92
    まとめ：(F1) 当たり  (F2) 当たり
    F1・F2 は当たり。(P) の 1 ステップのノルムは、粘度 0 で 1、中くらいの粘度で最大（6.33）。積のノルムの最大は、どの粘度でも 1.000000（この模型では、1 ステップの増幅は重ならない）。
    (G_s) は、係数が時間で変わらなければ 2 次（1.99・2.00）。係数が動く時（密度比 10）は 1.50〜2.08 で不規則。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

GAMMA = 1.0 - 1.0 / math.sqrt(2.0)
WIDTH, Y0 = 0.5, 0.137


class Model:
    def __init__(self, n, ratio, mu_h=0.02, mu_ratio=1.0, V=1.0):
        self.n, self.h, self.V = n, 1.0 / n, V
        self.rho_l, self.mu_h, self.mu_l = 1.0 / ratio, mu_h, mu_h / mu_ratio

    def _heavy(self, p, q, t):
        """区間 [p, q]（q − p ≤ 1）の中の、重い相の長さ。"""
        a = Y0 + self.V * t
        def hc(s):
            f = np.floor(s)
            return f * WIDTH + np.clip(s - f, 0.0, WIDTH)
        return hc(q - a) - hc(p - a)

    def mass(self, t):
        i = np.arange(self.n)
        hv = self._heavy(i * self.h, (i + 1) * self.h, t)
        return self.rho_l * self.h + (1.0 - self.rho_l) * hv

    def swept(self, t, tau):
        """時刻 t から τ の間に、面 y = ih（セル i の下の面）を通る質量（V ≥ 0）。"""
        i = np.arange(self.n)
        d = self.V * tau
        return self.rho_l * d + (1.0 - self.rho_l) * self._heavy(i * self.h - d, i * self.h, t)

    def K(self, t):
        i = np.arange(self.n)
        c0, c1 = (i - 0.5) * self.h, (i + 0.5) * self.h           # 面 i をはさむ 2 つの中心
        lh = self._heavy(c0, c1, t)
        cond = 1.0 / (lh / self.mu_h + (self.h - lh) / self.mu_l)
        Km = np.zeros((self.n, self.n))
        for k in range(self.n):
            km = (k - 1) % self.n
            Km[k, k] += cond[k]; Km[km, km] += cond[k]
            Km[k, km] -= cond[k]; Km[km, k] -= cond[k]
        return Km

    # --- 部品（行列） ---
    def T_d(self, t, tau):
        m, mf = self.mass(t), self.swept(t, tau)
        m2 = self.mass(t + tau)
        n = self.n
        T = np.zeros((n, n))
        for i in range(n):
            T[i, i] = (m[i] - mf[(i + 1) % n]) / m2[i]
            T[i, (i - 1) % n] = mf[i] / m2[i]
        return T

    def T_s(self, t, tau):
        m, mf, m2 = self.mass(t), self.swept(t, tau), self.mass(t + tau)
        n = self.n
        s, s2 = np.sqrt(m), np.sqrt(m2)
        P, Q = np.diag(s / (s + s2)), np.diag(s2 / (s + s2))
        F = np.zeros((n, n))                                     # 面 i の値 = ½(セル i−1 + セル i)
        Dm = np.zeros((n, n))                                    # (Dm x)_i = 𝓜_{i+1} x_{i+1} − 𝓜_i x_i（x は面の値）
        for i in range(n):
            F[i, i] = F[i, (i - 1) % n] = 0.5
            Dm[i, (i + 1) % n] += mf[(i + 1) % n]
            Dm[i, i] -= mf[i]
        return np.linalg.solve(np.diag(m2) + Dm @ F @ Q, np.diag(m) - Dm @ F @ P)

    def C_stiff(self, t, tau):
        m, Km = self.mass(t), self.K(t)
        R = np.linalg.solve(np.diag(m) + GAMMA * tau * Km, np.diag(m))
        eye = np.eye(self.n)
        return R @ (eye + ((1.0 - GAMMA) / GAMMA) * (R - eye))

    def C_half(self, t, tau):
        """b = (½, ½) の SDIRK2（同じ γ）。凍結した係数。"""
        m, Km = self.mass(t), self.K(t)
        R = np.linalg.solve(np.diag(m) + GAMMA * tau * Km, np.diag(m))
        eye = np.eye(self.n)
        f1 = (R - eye) / (GAMMA * tau)
        U2in = eye + (1.0 - 2.0 * GAMMA) * tau * f1
        f2 = (R @ U2in - U2in) / (GAMMA * tau)
        return eye + 0.5 * tau * (f1 + f2)

    # --- 時間の形（1 ステップの行列。t → t + τ） ---
    def step(self, form, t, tau):
        n = self.n
        eye = np.eye(n)
        if form == "P":
            T = self.T_d(t, tau)
            m2, K2 = self.mass(t + tau), self.K(t + tau)
            R = np.linalg.solve(np.diag(m2) + GAMMA * tau * K2, np.diag(m2))
            au = (T - eye) / tau
            U1 = R @ (eye + GAMMA * tau * au)
            k1 = (U1 - eye) / (GAMMA * tau)
            return R @ (eye + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * au)
        if form == "S":
            return self.C_stiff(t + tau, tau) @ self.T_d(t, tau)
        if form in ("Gd", "Gs"):
            T = self.T_d(t, tau) if form == "Gd" else self.T_s(t, tau)
            return self.C_stiff(t + tau, 0.5 * tau) @ T @ self.C_stiff(t, 0.5 * tau)
        raise ValueError(form)

    def norm(self, S, t0, t1):
        return float(np.linalg.norm((np.sqrt(self.mass(t1))[:, None] * S) / np.sqrt(self.mass(t0))[None, :], 2))


def sweep(md, form, C, nsteps=200):
    tau = C * md.h / md.V
    one, prod_max = 0.0, 0.0
    Pm = np.eye(md.n)
    for k in range(nsteps):
        S = md.step(form, k * tau, tau)
        one = max(one, md.norm(S, k * tau, (k + 1) * tau))
        Pm = S @ Pm
        prod_max = max(prod_max, md.norm(Pm, 0.0, (k + 1) * tau))
    return one, prod_max


def time_order(md, form, c0=0.8, n0=8):
    y = (np.arange(md.n) + 0.5) * md.h
    u0 = np.sin(2 * np.pi * y) + 0.5 * np.cos(4 * np.pi * y)
    sols = []
    t_end = n0 * c0 * md.h / md.V if md.V > 0 else n0 * c0 * md.h
    for lev in range(4):
        nst = n0 * 2**lev
        tau = t_end / nst
        u = u0.copy()
        for k in range(nst):
            u = md.step(form, k * tau, tau) @ u
        sols.append(u)
    d = [float(np.abs(sols[i] - sols[i + 1]).max()) for i in range(3)]
    return [math.log2(d[i] / d[i + 1]) for i in range(2)], d


def scalar_sup(kind):
    """g′ = −a(t) g、段 1・2 で z_i = τ a(t_i) ≥ 0。|g_1 / g_0| の、(z_1, z_2) の格子の上の最大。"""
    z = np.concatenate([[0.0], np.logspace(-3, 8, 331)])
    z1, z2 = np.meshgrid(z, z, indexing="ij")
    G1 = 1.0 / (1.0 + GAMMA * z1)
    if kind == "stiff":
        g = (1.0 - (1.0 - GAMMA) * z1 * G1) / (1.0 + GAMMA * z2)
    else:
        G2 = (1.0 - (1.0 - 2.0 * GAMMA) * z1 * G1) / (1.0 + GAMMA * z2)
        g = 1.0 - 0.5 * z1 * G1 - 0.5 * z2 * G2
    k = np.unravel_index(np.argmax(np.abs(g)), g.shape)
    zz = 1e12
    Rinf = (1.0 - (1.0 - GAMMA) * zz / (1.0 + GAMMA * zz)) / (1.0 + GAMMA * zz) if kind == "stiff" else (
        1.0 - 0.5 * zz / (1.0 + GAMMA * zz) - 0.5 * zz * (1.0 - (1.0 - 2.0 * GAMMA) * zz / (1.0 + GAMMA * zz)) / (1.0 + GAMMA * zz))
    return float(np.abs(g).max()), float(z1[k]), float(z2[k]), float(Rinf)


def tools():
    ok = {}
    md = Model(32, 1e3, mu_ratio=55.0)
    tau = 0.37 * md.h
    worst = dict(mom=0.0, td=0.0, ts=0.0, mass=0.0)
    for k in range(40):
        t = k * tau
        m, m2, mf = md.mass(t), md.mass(t + tau), md.swept(t, tau)
        worst["mass"] = max(worst["mass"], float(np.abs(m2 - (m + mf - np.roll(mf, -1))).max()))
        for name, T in (("td", md.T_d(t, tau)), ("ts", md.T_s(t, tau))):
            worst["mom"] = max(worst["mom"], float(np.abs(m2 @ T - m).max() / m.max()))
            sv = np.linalg.svd((np.sqrt(m2)[:, None] * T) / np.sqrt(m)[None, :], compute_uv=False)
            worst[name] = max(worst[name], float(sv.max() - 1.0) if name == "td" else float(np.abs(sv - 1.0).max()))
    ok["T1"] = worst["mom"] <= 1e-12 and worst["td"] <= 1e-12 and worst["ts"] <= 1e-9 and worst["mass"] <= 1e-15
    print("(T1) 質量の式の残り %.1e、運動量の総量（列ごと、相対）%.1e、‖T_d‖ − 1 の最大 %.1e、T_s の特異値の 1 からのずれ %.1e  %s" % (
        worst["mass"], worst["mom"], worst["td"], worst["ts"], "当たり" if ok["T1"] else "外れ"))
    Km = md.K(0.3)
    ev = np.linalg.eigvalsh(Km)
    cn = max(md.norm(md.C_stiff(0.3, s_ * tau), 0.3, 0.3) for s_ in (0.5, 1.0, 50.0))
    ch = max(md.norm(md.C_half(0.3, s_ * tau), 0.3, 0.3) for s_ in (0.5, 1.0, 50.0))
    ok["T2"] = float(np.abs(Km - Km.T).max()) == 0.0 and float(np.abs(Km.sum(axis=1)).max()) <= 1e-12 and ev[0] >= -1e-12 and cn <= 1.0 + 1e-12 and ch <= 1.0 + 1e-12
    print("(T2) K：対称、行の和の最大 %.1e、最小の固有値 %.1e。凍結した係数の段のノルム：硬い極限に正確な形 %.12f、b = (½, ½) の形 %.12f  %s" % (
        float(np.abs(Km.sum(axis=1)).max()), ev[0], cn, ch, "当たり" if ok["T2"] else "外れ"))
    s1, s2 = scalar_sup("stiff"), scalar_sup("half")
    ok["T3"] = abs(s1[0] - (1.0 - 2.0 * GAMMA) / GAMMA) <= 1e-3 and abs((1.0 - 2.0 * GAMMA) / GAMMA - math.sqrt(2.0)) <= 1e-12 and s2[0] <= 1.0 + 1e-12 and abs(s1[3]) <= 1e-9 and abs(s2[3]) <= 1e-9
    print("(T3) スカラー：硬い極限に正確な形の最大 %.5f（z_1 = %.1e、z_2 = %.1e。式 (1 − 2γ)/γ = %.5f）、b = (½, ½) の形の最大 %.12f、R(∞) = %.1e・%.1e  %s" % (
        s1[0], s1[1], s1[2], (1.0 - 2.0 * GAMMA) / GAMMA, s2[0], s1[3], s2[3], "当たり" if ok["T3"] else "外れ"))
    m0 = Model(32, 1.0, V=0.0)
    same = float(np.abs(m0.step("P", 0.0, 0.01) - m0.step("S", 0.0, 0.01)).max())
    o = time_order(m0, "P")[0]
    ok["T4"] = same <= 1e-12 and all(1.8 <= x <= 2.2 for x in o)
    print("(T4) 密度比 1・V = 0：(P) と (S) の差 %.1e、時間の次数 %.2f・%.2f  %s" % (same, o[0], o[1], "当たり" if ok["T4"] else "外れ"))
    fin = all(np.isfinite(sweep(Model(16, r, mu_ratio=55.0), f_, 0.37, 20)).all() for r in (1.0, 1e3) for f_ in ("P", "S", "Gd", "Gs")) and all(
        np.isfinite(time_order(Model(16, 10.0), f_)[1]).all() for f_ in ("P", "S", "Gd", "Gs"))
    ok["T5"] = bool(fin)
    print("(T5) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T5"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def stage_varying(md, kind, C, nsteps=200):
    """輸送なし・粘性だけ・g = √M u の変数で、段ごとに係数（その時刻の質量・粘度）を取った SDIRK2 の 1 ステップのノルムの最大。"""
    tau = C * md.h / md.V
    eye = np.eye(md.n)
    worst = 0.0
    c2 = 1.0 if kind == "stiff" else 1.0 - GAMMA
    for k in range(nsteps):
        t = k * tau
        A = []
        for tc in (t + GAMMA * tau, t + c2 * tau):
            sm = 1.0 / np.sqrt(md.mass(tc))
            A.append((sm[:, None] * md.K(tc)) * sm[None, :])
        G1 = np.linalg.inv(eye + GAMMA * tau * A[0])
        if kind == "stiff":
            S = np.linalg.solve(eye + GAMMA * tau * A[1], eye - (1.0 - GAMMA) * tau * A[0] @ G1)
        else:
            G2 = np.linalg.solve(eye + GAMMA * tau * A[1], eye - (1.0 - 2.0 * GAMMA) * tau * A[0] @ G1)
            S = eye - 0.5 * tau * (A[0] @ G1 + A[1] @ G2)
        worst = max(worst, float(np.linalg.norm(S, 2)))
    return worst


def momentum_defect(md, form, C, nsteps=60):
    tau = C * md.h / md.V
    Pm = np.eye(md.n)
    for k in range(nsteps):
        Pm = md.step(form, k * tau, tau) @ Pm
    m0, m1 = md.mass(0.0), md.mass(nsteps * tau)
    return float(np.abs(m1 @ Pm - m0).max() / m0.max())


FORMS = ("P", "S", "Gd", "Gs")


def main():
    hit = {}
    res = {}
    for ratio in (1.0, 10.0, 1e3):
        for mur in (1.0, 55.0):
            md = Model(32, ratio, mu_ratio=mur)
            for form in FORMS:
                res[(ratio, mur, form)] = sweep(md, form, 0.37) + (momentum_defect(md, form, 0.37),)
            print("(N) 密度比 %g、粘度比 %g：1 ステップのノルムの最大／積のノルムの最大 ｜ %s" % (
                ratio, mur, " ｜ ".join("%s %.6f／%.6f" % (f_, res[(ratio, mur, f_)][0], res[(ratio, mur, f_)][1]) for f_ in FORMS)), flush=True)
    hit["A1"] = all(max(res[k][:2]) <= 1.0 + 1e-9 for k in res if k[2] in ("S", "Gd", "Gs"))
    hit["A2"] = all(res[(1e3, mur, "P")][0] >= 1.5 for mur in (1.0, 55.0))
    hit["A3"] = all(res[(1.0, mur, "P")][0] <= 1.0 + 1e-9 for mur in (1.0, 55.0))
    mom = max(v[2] for v in res.values())
    hit["A5"] = mom <= 1e-10
    print("(M) 運動量の総量の変化（60 ステップ、相対）の最大：%.1e" % mom)
    od = {}
    for ratio in (10.0, 1e3):
        md = Model(32, ratio)
        for form in FORMS:
            od[(ratio, form)] = time_order(md, form)
        print("(O) 密度比 %g、時間の次数（格子を固定、τ を半分ずつ）：%s" % (ratio, " ｜ ".join("%s %.2f・%.2f" % (f_, od[(ratio, f_)][0][0], od[(ratio, f_)][0][1]) for f_ in FORMS)), flush=True)
    hit["A4"] = od[(10.0, "Gs")][0][1] >= 1.7 and all(0.7 <= od[(10.0, f_)][0][1] <= 1.3 for f_ in ("P", "S", "Gd"))
    md = Model(32, 1e3, mu_ratio=55.0)
    sv = {k: stage_varying(md, k, 0.37) for k in ("stiff", "half")}
    md2 = Model(32, 1e3, mu_h=2.0, mu_ratio=55.0)
    sv2 = {k: stage_varying(md2, k, 0.37) for k in ("stiff", "half")}
    print("(V) 段ごとに係数が違う SDIRK2（粘性だけ、密度比 1e3・粘度比 55）：硬い極限に正確な形 %.6f、b = (½, ½) の形 %.12f ｜ 粘度を 100 倍：%.6f、%.12f" % (sv["stiff"], sv["half"], sv2["stiff"], sv2["half"]))
    hit["A6"] = sv["half"] <= 1.0 + 1e-10 and sv2["half"] <= 1.0 + 1e-10
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in sorted(hit.items())))


def follow():
    hit = {}
    vals = []
    for mu in (0.0, 2e-4, 2e-3, 2e-2, 0.2, 2.0):
        md = Model(32, 1e3, mu_h=max(mu, 1e-300))
        vals.append((mu, sweep(md, "P", 0.37)))
    print("(F1) (P)、密度比 1e3、粘度比 1：μ_h ごとの、1 ステップのノルムの最大／積のノルムの最大：" + " ｜ ".join("%g：%.6f／%.6f" % (mu, v[0], v[1]) for mu, v in vals))
    hit["F1"] = vals[0][1][0] <= 1.0 + 1e-9 and max(v[0] for _, v in vals) >= 4.0
    o = time_order(Model(32, 1.0), "Gs")[0]
    print("(F2) (G_s)、密度比 1、V = 1：時間の次数 %.2f・%.2f" % (o[0], o[1]))
    hit["F2"] = all(x >= 1.9 for x in o)
    md = Model(32, 10.0)
    y = (np.arange(md.n) + 0.5) * md.h
    u0 = np.sin(2 * np.pi * y) + 0.5 * np.cos(4 * np.pi * y)
    t_end = 8 * 0.8 * md.h
    sols = []
    for lev in range(7):
        nst = 8 * 2**lev
        tau = t_end / nst
        u = u0.copy()
        for k in range(nst):
            u = md.step("Gs", k * tau, tau) @ u
        sols.append(u)
    d = [float(np.abs(sols[i] - sols[i + 1]).max()) for i in range(6)]
    print("(F3) (G_s)、密度比 10：隣り合う解の差 %s、次数 %s" % ("・".join("%.2e" % x for x in d), "・".join("%.2f" % math.log2(d[i] / d[i + 1]) for i in range(5))))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--follow" in sys.argv:
        follow()
    else:
        main()
