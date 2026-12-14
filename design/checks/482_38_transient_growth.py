"""#482 順 38（結合した 1 ステップの過渡の増幅と、時間とともに変わる作用素の安定）の自己点検。順 35 の模型（1 次元、動く界面）と、拘束つきの一般の小さい行列。

導いた式（#518 の 12 節）：試作の S1 の形（`prototypes/mac_v2/s1.py`：古い速度 u と、輸送の後の速度 us = T u から、終わりの時刻の係数の SDIRK2 を 2 段）は
     S1 = Q T + E、  Q = γ R (I + c R)、 E = ((1 − γ)²/γ) R (R − I)、 c = (1 − γ)/γ、
   R：段の解の作用素（(M′ + γτK′)⁻¹M′。圧力の拘束つきなら、拘束の下の解の作用素）。R は M′ の内積で自己随伴、固有値は [0, 1]。
   したがって ‖Q‖_{M′} ≤ 1、‖E‖_{M′} ≤ (1 − γ)²/(4γ) = 0.4268、
     ‖S1‖_{M → M′} ≤ 1 + ((1 − γ)²/(4γ)) √κ、 κ = max_i m′_i / m_i。
読む量（1 次元の模型。N = 32、C = 0.37）
   1 ステップのノルム（M_n → M_{n+1}）と、上の上界。
   **窓の積**：始めのステップ s と長さ L の全て（s = 0〜59、L ≤ 120）の上での ‖S_{s+L−1} ⋯ S_s‖（M_s → M_{s+L}）の最大。
   1 ステップのノルムが最大のステップの行列 B = M′^{1/2} S M^{-1/2} を、同じ物として繰り返した時の：冪のノルムの最大、数値域の半径、Kreiss の定数（|z| > 1 の格子の上の (|z| − 1)‖(zI − B)⁻¹‖ の最大）、固有値の絶対値の最大。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 分解の式：模型の S1 の行列（順 35 の `step("P")`）と、Q T + E の差が丸め（1e-11）。
    (T2) 拘束つきの一般の小さい例（乱数の対角の質量、乱数の半正定値 K、乱数の拘束 D。40 組）：拘束の下の段の解の作用素 R が、M′ で自己随伴・固有値 [0, 1]。
         段の式をそのまま解いた S1 と Q T + E の差が丸め。‖E‖_{M′} ≤ 0.4268。
    (T3) 数値域の半径・Kreiss の定数の計算：直交行列で 1・1（1e-6）、2 × 2 の Jordan 型 [[0.5, 5], [0, 0.5]] で、冪のノルムの最大が既知の値（直接の計算）と合い、Kreiss の定数 ≤ 冪のノルムの最大。

  1 段目の実行の記録（見込みの固定より前。`--tools`、1 秒未満）
    (T1) S1 の行列と Q T + E の差の最大 7.8e-16  当たり
    (T2) 拘束つきの一般の例 40 組：R の対称からのずれ 3.9e-16、固有値の範囲 [-7.15e-16, 0.997101]、分解の式の差（相対）5.1e-16、‖E‖ の最大 0.4268（上界 0.4268）  当たり
    (T3) 直交行列：数値域の半径 1.000000、Kreiss の定数 1.000000。Jordan 型：冪のノルムの最大 5.0495、Kreiss の定数 2.5992、数値域の半径 3.0000  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット 7b850e8 より後、実行より前に固定）
    組：密度比 1・10（μ_h = 2e-2）、密度比 1e3（μ_h = 2e-3・2e-2・0.2、粘度比 1）、密度比 1e3・粘度比 55。N = 32、C = 0.37。
    (K1) S1 の形の 1 ステップのノルムは、どのステップでも 1 + 0.4268 √κ_n 以下（κ_n：そのステップの m′/m の最大）。根拠：分解の式（道具の行 T1・T2）からの上界。
    (K2) 鎖の形（S・G_d）：1 ステップのノルムも、窓の積（始め 60 通り × 長さ 120 まで）の最大も、1 + 1e-9 以下（定理 35-1）。
    (K3) S1 の形の窓の積の最大は、1 ステップのノルムの最大の 1.5 倍以下（増幅は、ステップをまたいで掛け算で積もらない）。確からしさは中。
         外れた時の読み：S1 の形の増幅は、ステップをまたいで積もる（窓の長さとともに増えるかを、記録の「始め・長さ」で見る）。
    最悪のステップの行列を繰り返した時の、固有値・数値域の半径・Kreiss の定数・冪のノルムの最大は、記録（線なし）。

  2 段目の実行の記録
    1 回目（d2c8268 の後）：5 つ目の組の途中で止まった（記録だけの量「最悪のステップの行列を繰り返した冪」が発散して、特異値の計算が失敗）。
      その行列は固有値の絶対値が 1 を超える（1.44・4.44）。冪の計算に打ち切り（1e6 を超えたら inf）を入れて、流し直した。線を置いた行（K1〜K3）の計算は変えていない。
      止まる前に出ていた 4 つの組の値は、2 回目と同じ。
    2 回目（約 9 秒）：
    (W) 密度比 1、μ_h = 0.02、粘度比 1：P：1 ステップ 1.0000、窓の積 1.0000（始め 0・長さ 3） ｜ S：1 ステップ 1.0000、窓の積 1.0000（始め 0・長さ 1） ｜ Gd：1 ステップ 1.0000、窓の積 1.0000（始め 0・長さ 120）
         S1 の形：κ の最大 1.0、上界 1 + 0.4268√κ の最大 1.427（1 ステップのノルム − 上界 の最大 -4.27e-01）｜ 最悪のステップの行列を繰り返した時：固有値の絶対値の最大 1.0000、数値域の半径 1.0000、Kreiss の定数 1.0000、冪のノルムの最大 1.0000
    (W) 密度比 10、μ_h = 0.02、粘度比 1：P：1 ステップ 1.0000、窓の積 1.0000（始め 45・長さ 2） ｜ S：1 ステップ 1.0000、窓の積 1.0000（始め 0・長さ 1） ｜ Gd：1 ステップ 1.0000、窓の積 1.0000（始め 4・長さ 120）
         S1 の形：κ の最大 4.3、上界 1 + 0.4268√κ の最大 1.883（1 ステップのノルム − 上界 の最大 -5.08e-01）｜ 最悪のステップの行列を繰り返した時：固有値の絶対値の最大 0.9869、数値域の半径 0.9982、Kreiss の定数 0.9998、冪のノルムの最大 1.0000
    (W) 密度比 1000、μ_h = 0.002、粘度比 1：P：1 ステップ 1.4641、窓の積 1.4641（始め 44・長さ 1） ｜ S：1 ステップ 1.0000、窓の積 1.0000（始め 3・長さ 120） ｜ Gd：1 ステップ 1.0000、窓の積 1.0000（始め 6・長さ 120）
         S1 の形：κ の最大 364.6、上界 1 + 0.4268√κ の最大 9.149（1 ステップのノルム − 上界 の最大 -5.38e-01）｜ 最悪のステップの行列を繰り返した時：固有値の絶対値の最大 1.4394、数値域の半径 1.4493、Kreiss の定数 7.7901、冪のノルムの最大 inf
    (W) 密度比 1000、μ_h = 0.02、粘度比 1：P：1 ステップ 4.6272、窓の積 4.6258（始め 23・長さ 1） ｜ S：1 ステップ 1.0000、窓の積 1.0000（始め 16・長さ 1） ｜ Gd：1 ステップ 1.0000、窓の積 1.0000（始め 2・長さ 120）
         S1 の形：κ の最大 364.6、上界 1 + 0.4268√κ の最大 9.149（1 ステップのノルム − 上界 の最大 -5.38e-01）｜ 最悪のステップの行列を繰り返した時：固有値の絶対値の最大 4.4375、数値域の半径 4.5166、Kreiss の定数 8.6588、冪のノルムの最大 inf
    (W) 密度比 1000、μ_h = 0.2、粘度比 1：P：1 ステップ 6.3288、窓の積 6.3288（始め 53・長さ 1） ｜ S：1 ステップ 1.0000、窓の積 1.0000（始め 0・長さ 120） ｜ Gd：1 ステップ 1.0000、窓の積 1.0000（始め 31・長さ 120）
         S1 の形：κ の最大 364.6、上界 1 + 0.4268√κ の最大 9.149（1 ステップのノルム − 上界 の最大 -5.38e-01）｜ 最悪のステップの行列を繰り返した時：固有値の絶対値の最大 6.1374、数値域の半径 6.2263、Kreiss の定数 14.0614、冪のノルムの最大 inf
    (W) 密度比 1000、μ_h = 0.02、粘度比 55：P：1 ステップ 1.0230、窓の積 1.0230（始め 53・長さ 1） ｜ S：1 ステップ 1.0000、窓の積 1.0000（始め 44・長さ 2） ｜ Gd：1 ステップ 1.0000、窓の積 1.0000（始め 6・長さ 120）
         S1 の形：κ の最大 364.6、上界 1 + 0.4268√κ の最大 9.149（1 ステップのノルム − 上界 の最大 -5.38e-01）｜ 最悪のステップの行列を繰り返した時：固有値の絶対値の最大 0.9566、数値域の半径 0.9980、Kreiss の定数 0.9998、冪のノルムの最大 1.0230
    まとめ：(K1) 当たり  (K2) 当たり  (K3) 当たり
"""

from __future__ import annotations

import importlib.util
import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("m35", os.path.join(_here, "482_35_moving_mass_time.py"))
M35 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M35)
GAMMA = M35.GAMMA
CC = (1.0 - GAMMA) / GAMMA
EBOUND = (1.0 - GAMMA) ** 2 / (4.0 * GAMMA)


def decomposition(md, t, tau):
    m2, K2 = md.mass(t + tau), md.K(t + tau)
    R = np.linalg.solve(np.diag(m2) + GAMMA * tau * K2, np.diag(m2))
    eye = np.eye(md.n)
    Q = GAMMA * R @ (eye + CC * R)
    Eop = ((1.0 - GAMMA) ** 2 / GAMMA) * R @ (R - eye)
    return Q, Eop, md.T_d(t, tau)


def mnorm(S, m_in, m_out):
    return float(np.linalg.norm((np.sqrt(m_out)[:, None] * S) / np.sqrt(m_in)[None, :], 2))


def numerical_radius(B, nth=180):
    best = 0.0
    for th in np.linspace(0.0, 2.0 * np.pi, nth, endpoint=False):
        H = 0.5 * (np.exp(1j * th) * B + np.exp(-1j * th) * B.conj().T)
        best = max(best, float(np.linalg.eigvalsh(H)[-1]))
    return best


def kreiss(B, nr=40, nth=72):
    n = B.shape[0]
    eye = np.eye(n)
    best = 0.0
    for eps in np.logspace(-4, 1, nr):
        for th in np.linspace(0.0, 2.0 * np.pi, nth, endpoint=False):
            z = (1.0 + eps) * np.exp(1j * th)
            smin = np.linalg.svd(z * eye - B, compute_uv=False)[-1]
            best = max(best, eps / smin)
    return best


def power_max(B, kmax=400):
    P = np.eye(B.shape[0])
    best = 0.0
    for _ in range(kmax):
        P = B @ P
        best = max(best, float(np.linalg.norm(P, 2)))
        if best > 1e6:                                           # 発散（固有値の絶対値 > 1）：打ち切る
            return float("inf")
    return best


def window_sup(md, form, C=0.37, starts=60, length=120):
    tau = C * md.h / md.V
    steps = [md.step(form, k * tau, tau) for k in range(starts + length)]
    masses = [md.mass(k * tau) for k in range(starts + length + 1)]
    one = [mnorm(steps[k], masses[k], masses[k + 1]) for k in range(starts + length)]
    best, arg = 0.0, (0, 0)
    for s in range(starts):
        P = np.eye(md.n)
        for L in range(1, length + 1):
            P = steps[s + L - 1] @ P
            v = mnorm(P, masses[s], masses[s + L])
            if v > best:
                best, arg = v, (s, L)
    kap = [float((masses[k + 1] / masses[k]).max()) for k in range(starts + length)]
    return max(one), best, arg, one, kap, steps, masses


def tools():
    ok = {}
    d1 = 0.0
    for ratio, mu in ((1e3, 2e-2), (1e3, 0.2), (10.0, 2e-2)):
        md = M35.Model(32, ratio, mu_h=mu)
        tau = 0.37 * md.h
        for k in range(20):
            Q, Eop, T = decomposition(md, k * tau, tau)
            d1 = max(d1, float(np.abs(md.step("P", k * tau, tau) - (Q @ T + Eop)).max()))
    ok["T1"] = d1 <= 1e-11
    print("(T1) S1 の行列と Q T + E の差の最大 %.1e  %s" % (d1, "当たり" if ok["T1"] else "外れ"))
    rng = np.random.default_rng(8)
    worst = dict(sym=0.0, lo=1.0, hi=0.0, dec=0.0, en=0.0)
    for _ in range(40):
        n, nc = 12, 4
        m2 = rng.uniform(0.001, 1.0, n)
        a = rng.standard_normal((n, n))
        K = a @ a.T * rng.uniform(0.01, 10.0)
        D = rng.standard_normal((nc, n))
        tau = 0.1
        A = np.diag(m2) + GAMMA * tau * K
        Ai = np.linalg.inv(A)
        # 拘束の下の段：A U + Dᵀ p = M′ w、D U = 0  →  U = R w
        Sch = D @ Ai @ D.T
        R = (Ai - Ai @ D.T @ np.linalg.solve(Sch, D @ Ai)) @ np.diag(m2)
        sm = np.sqrt(m2)
        Rs = (sm[:, None] * R) / sm[None, :]
        worst["sym"] = max(worst["sym"], float(np.abs(Rs - Rs.T).max()))
        ev = np.linalg.eigvalsh(0.5 * (Rs + Rs.T))
        worst["lo"], worst["hi"] = min(worst["lo"], float(ev[0])), max(worst["hi"], float(ev[-1]))
        T = rng.standard_normal((n, n))
        eye = np.eye(n)
        au = (T - eye) / tau
        U1 = R @ (eye + GAMMA * tau * au)
        k1 = (U1 - eye) / (GAMMA * tau)
        S1 = R @ (eye + (1.0 - GAMMA) * tau * k1 + GAMMA * tau * au)
        Q = GAMMA * R @ (eye + CC * R)
        Eop = ((1.0 - GAMMA) ** 2 / GAMMA) * R @ (R - eye)
        worst["dec"] = max(worst["dec"], float(np.abs(S1 - (Q @ T + Eop)).max() / np.abs(S1).max()))
        worst["en"] = max(worst["en"], mnorm(Eop, m2, m2))
    ok["T2"] = worst["sym"] <= 1e-10 and worst["lo"] >= -1e-10 and worst["hi"] <= 1.0 + 1e-10 and worst["dec"] <= 1e-10 and worst["en"] <= EBOUND + 1e-10
    print("(T2) 拘束つきの一般の例 40 組：R の対称からのずれ %.1e、固有値の範囲 [%.2e, %.6f]、分解の式の差（相対）%.1e、‖E‖ の最大 %.4f（上界 %.4f）  %s" % (
        worst["sym"], worst["lo"], worst["hi"], worst["dec"], worst["en"], EBOUND, "当たり" if ok["T2"] else "外れ"))
    Qo = np.linalg.qr(rng.standard_normal((6, 6)))[0]
    J = np.array([[0.5, 5.0], [0.0, 0.5]])
    pj = max(float(np.linalg.norm(np.linalg.matrix_power(J, k), 2)) for k in range(1, 60))
    kj = kreiss(J)
    ok["T3"] = abs(numerical_radius(Qo) - 1.0) <= 1e-6 and abs(kreiss(Qo) - 1.0) <= 1e-6 and abs(power_max(J) - pj) <= 1e-12 and kj <= pj + 1e-9 and kj > 1.0
    print("(T3) 直交行列：数値域の半径 %.6f、Kreiss の定数 %.6f。Jordan 型：冪のノルムの最大 %.4f、Kreiss の定数 %.4f、数値域の半径 %.4f  %s" % (
        numerical_radius(Qo), kreiss(Qo), pj, kj, numerical_radius(J), "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


CONFIGS = ((1.0, 2e-2, 1.0), (10.0, 2e-2, 1.0), (1e3, 2e-3, 1.0), (1e3, 2e-2, 1.0), (1e3, 0.2, 1.0), (1e3, 2e-2, 55.0))


def main():
    hit = dict(K1=True, K2=True, K3=True)
    for ratio, mu, mur in CONFIGS:
        md = M35.Model(32, ratio, mu_h=mu, mu_ratio=mur)
        row = []
        for form in ("P", "S", "Gd"):
            one, wsup, arg, ones, kap, steps, masses = window_sup(md, form)
            row.append((form, one, wsup, arg))
            if form == "P":
                slack = max(o - (1.0 + EBOUND * math.sqrt(k_)) for o, k_ in zip(ones, kap))
                hit["K1"] = hit["K1"] and slack <= 1e-9
                hit["K3"] = hit["K3"] and wsup <= 1.5 * one
                kw = int(np.argmax(ones))
                Bm = (np.sqrt(masses[kw + 1])[:, None] * steps[kw]) / np.sqrt(masses[kw])[None, :]
                extra = (float(np.abs(np.linalg.eigvals(Bm)).max()), numerical_radius(Bm), kreiss(Bm), power_max(Bm), max(kap), max(1.0 + EBOUND * math.sqrt(k_) for k_ in kap), slack)
            else:
                hit["K2"] = hit["K2"] and wsup <= 1.0 + 1e-9 and one <= 1.0 + 1e-9
        print("(W) 密度比 %g、μ_h = %g、粘度比 %g：" % (ratio, mu, mur) + " ｜ ".join("%s：1 ステップ %.4f、窓の積 %.4f（始め %d・長さ %d）" % (f_, o_, w_, a_[0], a_[1]) for f_, o_, w_, a_ in row))
        print("     S1 の形：κ の最大 %.1f、上界 1 + 0.4268√κ の最大 %.3f（1 ステップのノルム − 上界 の最大 %.2e）｜ 最悪のステップの行列を繰り返した時：固有値の絶対値の最大 %.4f、数値域の半径 %.4f、Kreiss の定数 %.4f、冪のノルムの最大 %.4f" % (
            extra[4], extra[5], extra[6], extra[0], extra[1], extra[2], extra[3]), flush=True)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    else:
        main()
