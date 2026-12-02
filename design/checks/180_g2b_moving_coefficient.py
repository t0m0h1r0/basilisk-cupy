"""#180（G2b。F・B の 1 問 2026-12-02）：なめらかで一様に動く粘度 μ(x − Ut) に、今の段（輸送 + 粘性の SDIRK2）を当てた時の、
長い時間の誤差の式の検算。空間は厳密に近い形（周期・スペクトル、輸送は厳密な並進）にして、時間の誤差だけを見る。
**式・予測は、流す前に、このコミットに固定して push する。**

式（D の導出。w' = (A(t) + B) w、B = −U ∂x、A(t) = ∂x μ(x − Ut) ∂x、Ȧ = [B, A] = −U ∂x μ' ∂x。密度は一様）
  今の段（P1b、密度一様）：ũ = (I − (τ/2)A_n)^{-1} w、a = (e^{τB} − I) ũ / τ、修正の段は u' = A_θ u + a の SDIRK2（A_θ は時刻 t_n + θτ の配置。
  今の S1 は θ = 1）。τ で展開すると、1 ステップの局所の誤差は
      d = (θ − 1/2) τ² [B, A] w + O(τ³) = −(θ − 1/2) τ² U (μ' w_x)_x + O(τ³)
  したがって、長い時間の誤差は e(t) ≈ (θ − 1/2) τ ∫ Φ(t, s) [B, A](s) w(s) ds：**Δt の 1 次、U に比例、μ' に比例、θ = 1/2 で消え、
  θ = 0 と 1 で符号が逆**。輸送を先に済ませる形（lie：R(τA_{n+1}) e^{τB} w）は、局所の誤差が O(τ³)（並進と拡散が交換する）。
模型  周期 [0, 1)、n = 64、スペクトルの微分。μ = 1e-2 (1 + 0.6 sin 2π(x − Ut))、w₀ = sin 2πx + 0.5 cos 4πx、T = 0.5。
      参照は lie の形の τ = T/4096。誤差は T での最大の差。
予測（固定）
  (M1) θ = 1（今の段）：U = 1 で、τ = T/64 → T/128 の誤差の比が [1.8, 2.2]（1 次）。
  (M2) θ = 1/2：比が [3.5, 4.5]（2 次）。lie の形：比が [3.5, 4.5]。
  (M3) θ = 0 の誤差の場は、θ = 1 の誤差の場の符号を逆にした物に近い：‖e₀ + e₁‖ / ‖e₁‖ <= 0.15（τ = T/128、U = 1）。
  (M4) U への依り方：θ = 1、τ = T/128 で、誤差の最大が U = 0.5・1・2 でほぼ比例：比（U = 1 / 0.5、2 / 1）が [1.6, 2.4]。U = 0 では 2 次（比 [3.5, 4.5]）。
  (M5) 式の直の確かめ：1 ステップの局所の誤差（厳密な 1 ステップ = 参照の細かい刻み）と、(θ − 1/2) τ² [B, A] w の差が、τ = T/256 で、
       式の値の 10 % 以下（θ = 1、U = 1）。
"""

from __future__ import annotations

import math

import numpy as np

N, T, GAM = 64, 0.5, 1.0 - 1.0 / math.sqrt(2.0)
X = np.arange(N) / N
KW = 2j * np.pi * np.fft.fftfreq(N, 1.0 / N)
F = np.fft.fft(np.eye(N), axis=0)
D = np.real(np.fft.ifft(KW[:, None] * F, axis=0))             # spectral derivative matrix


def shift(s):                                                 # (S f)(x) = f(x - s), spectral
    return np.real(np.fft.ifft(np.exp(-KW * s)[:, None] * F, axis=0))


def A(t, U):
    return D @ np.diag(1e-2 * (1.0 + 0.6 * np.sin(2 * np.pi * (X - U * t)))) @ D


def sdirk(Am, w, a, tau):
    I = np.eye(N)
    M = I - GAM * tau * Am
    U1 = np.linalg.solve(M, w + GAM * tau * a)
    k1 = (U1 - w) / (GAM * tau)
    return np.linalg.solve(M, w + (1.0 - GAM) * tau * k1 + GAM * tau * a)


def step(w, t, tau, U, kind):
    S = shift(U * tau)
    if kind == "lie":
        return sdirk(A(t + tau, U), S @ w, 0.0 * w, tau)
    theta = kind
    ut = np.linalg.solve(np.eye(N) - 0.5 * tau * A(t, U), w)
    a = (S @ ut - ut) / tau
    return sdirk(A(t + theta * tau, U), w, a, tau)


def run(steps, U, kind, T_=T):
    tau = T_ / steps
    w = np.sin(2 * np.pi * X) + 0.5 * np.cos(4 * np.pi * X)
    for k in range(steps):
        w = step(w, k * tau, tau, U, kind)
    return w


def main():
    ok = True
    ref = {U: run(4096, U, "lie") for U in (0.0, 0.5, 1.0, 2.0)}
    err = lambda steps, U, kind: run(steps, U, kind) - ref[U]          # noqa: E731
    mx = lambda v: float(np.abs(v).max())                              # noqa: E731
    r1 = mx(err(64, 1.0, 1.0)) / mx(err(128, 1.0, 1.0))
    rh = mx(err(64, 1.0, 0.5)) / mx(err(128, 1.0, 0.5))
    rl = mx(err(64, 1.0, "lie")) / mx(err(128, 1.0, "lie"))
    m1, m2 = 1.8 <= r1 <= 2.2, 3.5 <= rh <= 4.5 and 3.5 <= rl <= 4.5
    print("(M1) %s  θ = 1 の比 %.2f（誤差 %.3e → %.3e）" % ("当たり" if m1 else "外れ", r1, mx(err(64, 1.0, 1.0)), mx(err(128, 1.0, 1.0))))
    print("(M2) %s  θ = 1/2 の比 %.2f（誤差 %.3e）、lie の比 %.2f（誤差 %.3e）" % ("当たり" if m2 else "外れ", rh, mx(err(128, 1.0, 0.5)), rl, mx(err(128, 1.0, "lie"))))
    e1, e0 = err(128, 1.0, 1.0), err(128, 1.0, 0.0)
    q = float(np.linalg.norm(e0 + e1) / np.linalg.norm(e1))
    m3 = q <= 0.15
    print("(M3) %s  ‖e₀ + e₁‖/‖e₁‖ = %.3f" % ("当たり" if m3 else "外れ", q))
    eu = {U: mx(err(128, U, 1.0)) for U in (0.5, 1.0, 2.0)}
    r0 = mx(err(64, 0.0, 1.0)) / mx(err(128, 0.0, 1.0))
    m4 = 1.6 <= eu[1.0] / eu[0.5] <= 2.4 and 1.6 <= eu[2.0] / eu[1.0] <= 2.4 and 3.5 <= r0 <= 4.5
    print("(M4) %s  誤差（U = 0.5・1・2）%.3e %.3e %.3e、比 %.2f・%.2f。U = 0 の比 %.2f" % (
        "当たり" if m4 else "外れ", eu[0.5], eu[1.0], eu[2.0], eu[1.0] / eu[0.5], eu[2.0] / eu[1.0], r0))
    tau, U, t0 = T / 256, 1.0, 0.1
    w = run(int(round(t0 / (T / 4096))), U, "lie", T_=t0)
    one = step(w, t0, tau, U, 1.0)
    exact = w.copy()
    for k in range(64):
        exact = step(exact, t0 + k * tau / 64, tau / 64, U, "lie")
    d = one - exact
    B = -U * D
    comm = B @ A(t0, U) - A(t0, U) @ B
    form = 0.5 * tau ** 2 * (comm @ w)
    rel = float(np.linalg.norm(d - form) / np.linalg.norm(form))
    m5 = rel <= 0.10
    print("(M5) %s  局所の誤差と式の差／式 = %.3f（‖d‖ = %.3e、‖式‖ = %.3e）" % ("当たり" if m5 else "外れ", rel, np.linalg.norm(d), np.linalg.norm(form)))
    ok = m1 and m2 and m3 and m4 and m5
    print("全て当たり" if ok else "外れあり")


if __name__ == "__main__":
    main()
