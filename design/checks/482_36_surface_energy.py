"""#482 順 36（表面エネルギーの離散の定義と、その変分としての表面張力）の自己点検。幾何だけ（流れは解かない）。
円（半径 R = 0.25、中心は格子とそろえない）の、厳密な体積率・列の高さから。

候補
  (36-A) 列の高さ H_i（= その列の体積率の和 × h。界面が、その向きの 1 価の関数の所）の折れ線の長さ：L_h = Σ_i ℓ_{i+½}、ℓ_{i+½} = √(h² + (H_{i+1} − H_i)²)。
         変分の曲率：κ_i = (1/h) ∂L_h/∂H_i の符号を変えた物 = −(s_{i+½} − s_{i−½})/h、s_{i+½} = (H_{i+1} − H_i)/ℓ_{i+½}。
  (36-B) 体積率の勾配の大きさの和：L_h = Σ_セル |∇_h f| h²（中心の差分）。
行
  (S1) (36-A) の変分の曲率の、円での誤差（傾き 0.75 以下の列の上の最大）と次数。比べる物：ふつうの高さ関数の曲率 −H″/(1 + H′²)^{3/2}（中心の差分）。
  (S1b) (36-A) の変分の曲率の、列の間のばらつき（最大 − 最小）：静止の円に、初めに働く不釣り合いの大きさ。
  (S2) (36-B) の長さの、円での相対の誤差 L_h/(2πR) − 1 と、格子への依り方。
  (S3) エネルギーの収支（列の模型）：dH_i = −(Q_{i+½} − Q_{i−½}) τ / h（Q：列の間の体積の流束。乱数）、力 F_{i+½} = −(ψ_{i+1} − ψ_i)/h、ψ_i = ∂E_σ/∂H_i·(1/h)… の仕事 W = τ Σ F Q h と −ΔE_σ の差の、τ への依り方。
       ψ を始めの状態で取る形と、始めと終わりの中間の状態で取る形。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 円とセルの重なりの面積：全ての和 = πR²（1e-12）。列の高さ（上半分）の和 × h = πR²/2（1e-12）。
    (T2) 直線の界面（傾き 0.3）：(36-A) の長さが厳密（1e-12）、変分の曲率が 0（1e-10）。放物線 y = a x²（列の平均は厳密）：変分の曲率の誤差の次数 [1.8, 2.2]。
    (T3) 格子にそろう直線の界面：(36-B) の長さが厳密（1e-12）。
    (T4) (S3) の恒等式：流束 0 で ΔE_σ = 0。通し（値は出さない）。

  1 段目の実行の記録（見込みの固定より前。`--tools`、1 秒未満）
    1 回目：(T4) で 0 での割り算（流束 0 の時の、相対の差の式）で止まった。台本の作りの誤り。相対の差を「仕事が 0 なら 0」に直して流し直した。
    2 回目：
    (T1) 面積：セルの和 − πR² = 0.0e+00、列の高さの和 × h − πR²/2 = 0.0e+00  当たり
    (T2) 直線：長さの誤差 -2.2e-16、変分の曲率の最大 4.0e-13。放物線：変分の曲率の誤差 1.25e-04・3.12e-05・7.81e-06（次数 2.00・2.00）  当たり
    (T3) 格子にそろう直線（周期で 2 本）：(36-B) の長さ − 2 = 0.0e+00  当たり
    (T4) 流束 0 で ΔE = 0.0e+00。通し：有限 True  当たり
    道具の行：(T1) 当たり  (T2) 当たり  (T3) 当たり  (T4) 当たり

  2 段目（引数なし）の見込み（道具の記録のコミット cf9eb8d より後、実行より前に固定。線は動かさない）
    格子 N = 64・128・256・512、円の中心のずれ 3 通り。次数は、ずれごとに、最後の 2 組で読む。
    (S1) (36-A) の変分の曲率の誤差：3 通りの全てで、最後の 2 組の次数が [1.7, 2.3]（折れ線の長さの微分は、(h′/√(1 + h′²))′ の 2 次の差分）。
         変分の曲率のばらつきと、ふつうの高さ関数の曲率は記録。
    (S2) (36-B) の長さ：相対の誤差が N = 512 で 1 % 以上、かつ、N = 256 → 512 で 1.5 分の 1 より小さくは減らない（3 通りの全て）。
         根拠：勾配の成分ごとの和は射影した長さに厳密に等しいが、大きさの和は、セルごとの勾配の向きがそろわない分だけ大きい（三角不等式）。階段の並びは格子を細かくしても同じ形。
    (S3) 列の模型のエネルギーの収支：ψ を始めの状態で取ると、相対の差は τ の 1 次（次数 [0.8, 1.2]）。中間の状態で取ると 2 次（[1.7, 2.3]）。

  2 段目の実行の記録（66ecdfa の後。約 1 秒）
    (S1) 中心のずれ (0.0137, -0.0071)：変分の曲率の誤差 1.24e-02・3.05e-03・7.89e-04・2.01e-04（次数 2.02・1.95・1.98）｜ 高さ関数の曲率の誤差 9.04e-03・2.24e-03・5.66e-04・1.42e-04（次数 2.01・1.98・1.99）｜ 変分の曲率のばらつき 8.47e-03・2.08e-03・5.45e-04・1.40e-04
    (S2) 同：(36-B) の長さの相対の誤差 0.0130・0.0135・0.0136・0.0137
    (S1) 中心のずれ (0.0041, 0.0113)：変分の曲率の誤差 1.19e-02・3.18e-03・7.64e-04・2.01e-04（次数 1.91・2.06・1.92）｜ 高さ関数の曲率の誤差 8.90e-03・2.27e-03・5.59e-04・1.43e-04（次数 1.97・2.02・1.97）｜ 変分の曲率のばらつき 8.00e-03・2.20e-03・5.20e-04・1.40e-04
    (S2) 同：(36-B) の長さの相対の誤差 0.0129・0.0134・0.0136・0.0137
    (S1) 中心のずれ (0.0293, -0.0019)：変分の曲率の誤差 1.24e-02・3.06e-03・7.89e-04・2.01e-04（次数 2.02・1.95・1.98）｜ 高さ関数の曲率の誤差 9.04e-03・2.24e-03・5.66e-04・1.42e-04（次数 2.01・1.98・1.99）｜ 変分の曲率のばらつき 8.46e-03・2.08e-03・5.44e-04・1.40e-04
    (S2) 同：(36-B) の長さの相対の誤差 0.0132・0.0135・0.0137・0.0137
    (S3) エネルギーの収支の相対の差 |ΔE + W| / |W|（τ = 1e-2・5e-3・2.5e-3）：始めの状態の ψ 9.64e+00・7.09e+00・4.57e+00（次数 0.44・0.63）｜ 中間の状態の ψ 1.12e-01・8.29e-02・5.82e-02（次数 0.44・0.51）
    まとめ：(S1) 当たり  (S2) 当たり  (S3) 外れ
    (S3) の外れの中身：相対の差が 9.6〜4.6（始めの状態）・0.11〜0.06（中間）で、次数は 0.4〜0.6。τ = 1e-2〜2.5e-3 では、1 ステップの列の高さの変化 τ·|dQ/dx| が 0.06〜0.25 で、
      セルの幅 h = 0.0156 の 4〜16 倍：τ の展開が効く範囲の外。D が τ の大きさを見積もらずに置いた（台本の作りの誤り）。

  3 段目（`--follow`。(S3) の読み直し。1 回だけ。見込みは、この記録より後・実行より前に固定）
    τ を、列の高さの変化がセルの幅の 0.1 倍以下になる大きさに（実行の中で確かめる：max|ΔH|/h ≤ 0.1）。τ = 4e-5・2e-5・1e-5。線は (S3) と同じ：始めの状態 [0.8, 1.2]、中間の状態 [1.7, 2.3]。
    これも外れたら、(S3) は「読めない」として止める（線を動かさない）。

  3 段目の実行の記録（f5e1989 の後。1 秒未満）
    (S3') max|ΔH|/h = 0.158（τ = 4e-5）。相対の差：始めの状態の ψ 9.53e-02・4.77e-02・2.39e-02（次数 1.00・1.00）｜ 中間の状態の ψ 4.56e-05・1.15e-05・2.88e-06（次数 1.99・1.99）
    まとめ：(S3') 外れ
    中身：次数は線の中（始めの状態 1.00・1.00、中間の状態 1.99・1.99）。しかし、置いた前提（max|ΔH|/h ≤ 0.1）が、最も大きい τ で 0.158 で、満たされていない（τ = 2e-5・1e-5 では 0.079・0.040）。
    決めた通り、(S3) は「読めない」として止める。収支の τ への依り方は、Taylor の展開からの導出（#518 の 10.1 節）だけを根拠にし、この数値は記録に留める。
"""

from __future__ import annotations

import math
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

RC, CX, CY = 0.25, 0.5 + 0.0137, 0.5 - 0.0071


def _G(t):
    t = np.clip(t, -RC, RC)
    return 0.5 * (t * np.sqrt(RC * RC - t * t) + RC * RC * np.arcsin(t / RC))


def circle_area(x0, y0, wx, wy):
    x1, y1 = x0 + wx, y0 + wy
    cand = [x0, x1, CX - RC + 0.0 * x0, CX + RC + 0.0 * x0]
    for yy in (y0, y1):
        d = RC * RC - (yy - CY) ** 2
        rt = np.sqrt(np.maximum(d, 0.0))
        cand += [np.where(d > 0.0, CX - rt, x0), np.where(d > 0.0, CX + rt, x0)]
    xs = np.sort(np.clip(np.stack(cand, axis=-1), x0[..., None], x1[..., None]), axis=-1)
    area = np.zeros_like(x0)
    for k in range(xs.shape[-1] - 1):
        a, b = xs[..., k], xs[..., k + 1]
        tm = 0.5 * (a + b) - CX
        sm = np.sqrt(np.maximum(RC * RC - tm * tm, 0.0))
        top, bot = CY + sm, CY - sm
        dG = _G(b - CX) - _G(a - CX)
        tp = np.where(top >= y1, y1 * (b - a), CY * (b - a) + dG)
        bp = np.where(bot <= y0, y0 * (b - a), CY * (b - a) - dG)
        live = (np.abs(tm) < RC) & (top > y0) & (bot < y1) & (b > a)
        area += np.where(live, tp - bp, 0.0)
    return area


def fractions(n):
    h = 1.0 / n
    i = np.arange(n)
    X, Y = np.meshgrid(i * h, i * h, indexing="ij")
    return circle_area(X, Y, h + 0.0 * X, h + 0.0 * X) / h**2


def column_heights(n):
    """上半分の弧 y = CY + √(R² − (x − CX)²) の、列ごとの平均の高さ（CY からの高さ）。厳密。"""
    h = 1.0 / n
    x0 = np.arange(n) * h
    return (_G(x0 + h - CX) - _G(x0 - CX)) / h, x0 + 0.5 * h


def var_curv(H, h):
    dH = np.roll(H, -1) - H
    s = dH / np.sqrt(h * h + dH * dH)                             # 端 i+½
    return -(s - np.roll(s, 1)) / h


def hf_curv(H, h):
    d1 = (np.roll(H, -1) - np.roll(H, 1)) / (2.0 * h)
    d2 = (np.roll(H, -1) - 2.0 * H + np.roll(H, 1)) / h**2
    return -d2 / (1.0 + d1 * d1) ** 1.5


def tv_length(f, h):
    gx = (np.roll(f, -1, 0) - np.roll(f, 1, 0)) / (2.0 * h)
    gy = (np.roll(f, -1, 1) - np.roll(f, 1, 1)) / (2.0 * h)
    return float(np.sqrt(gx * gx + gy * gy).sum() * h * h)


def energy_defect(n, tau, mid, seed=3):
    """列の模型：E = Σ ℓ。流束 Q（乱数、滑らか）で 1 ステップ。戻り値：|ΔE + W| ÷ |W|。"""
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    H = 0.3 + 0.1 * np.sin(2 * np.pi * x) + 0.05 * np.cos(6 * np.pi * x)
    rng = np.random.default_rng(seed)
    a = rng.standard_normal(4)
    Q = sum(a[k] * np.sin(2 * np.pi * (k + 1) * (x + 0.5 * h) + k) for k in range(4))      # 端 i+½ の流束
    def E(Hc):
        d = np.roll(Hc, -1) - Hc
        return float(np.sqrt(h * h + d * d).sum())
    def psi(Hc):                                                  # ∂E/∂H_i
        d = np.roll(Hc, -1) - Hc
        s = d / np.sqrt(h * h + d * d)
        return -(s - np.roll(s, 1))
    H2 = H - tau * (Q - np.roll(Q, 1)) / h
    p = psi(0.5 * (H + H2)) if mid else psi(H)
    F = -(np.roll(p, -1) - p)                                    # 端 i+½ の力（−∂E/∂(流束の時間積分) の形）
    W = tau * float((F * Q).sum()) / h
    dE = E(H2) - E(H)
    return (abs(dE + W) / abs(W) if W != 0.0 else 0.0), dE, W


def tools():
    ok = {}
    n = 64
    h = 1.0 / n
    f = fractions(n)
    H, xc = column_heights(n)
    ok["T1"] = abs(f.sum() * h * h - math.pi * RC**2) <= 1e-12 and abs(H.sum() * h - 0.5 * math.pi * RC**2) <= 1e-12
    print("(T1) 面積：セルの和 − πR² = %.1e、列の高さの和 × h − πR²/2 = %.1e  %s" % (f.sum() * h * h - math.pi * RC**2, H.sum() * h - 0.5 * math.pi * RC**2, "当たり" if ok["T1"] else "外れ"))
    x = (np.arange(n) + 0.5) * h
    Hl = 0.2 + 0.3 * x
    dl = (np.roll(Hl, -1) - Hl)[:-1]
    Ll = float(np.sqrt(h * h + dl * dl).sum())
    kl = float(np.abs(var_curv(Hl, h)[2:-2]).max())
    errs = []
    for m in (64, 128, 256):
        hm = 1.0 / m
        x0 = np.arange(m) * hm
        a = 0.8
        Hp = a * ((x0 + hm - 0.5) ** 3 - (x0 - 0.5) ** 3) / (3.0 * hm)             # y = a (x − 0.5)² の列の平均
        xm = x0 + 0.5 * hm
        exact = -2.0 * a / (1.0 + (2.0 * a * (xm - 0.5)) ** 2) ** 1.5
        sel = np.abs(xm - 0.5) <= 0.3
        errs.append(float(np.abs(var_curv(Hp, hm) - exact)[sel].max()))
    op = [math.log2(errs[i] / errs[i + 1]) for i in (0, 1)]
    ok["T2"] = abs(Ll - (1.0 - h) * math.sqrt(1.0 + 0.09)) <= 1e-12 and kl <= 1e-10 and all(1.8 <= o <= 2.2 for o in op)
    print("(T2) 直線：長さの誤差 %.1e、変分の曲率の最大 %.1e。放物線：変分の曲率の誤差 %s（次数 %.2f・%.2f）  %s" % (
        Ll - (1.0 - h) * math.sqrt(1.09), kl, "・".join("%.2e" % e for e in errs), op[0], op[1], "当たり" if ok["T2"] else "外れ"))
    fa = np.zeros((n, n))
    fa[:, : n // 2] = 1.0
    fa[:, n // 2] = 0.37
    ok["T3"] = abs(tv_length(fa, h) - 2.0) <= 1e-12                # 周期なので、界面は 2 本（y = 0 と y ≈ 0.5）
    print("(T3) 格子にそろう直線（周期で 2 本）：(36-B) の長さ − 2 = %.1e  %s" % (tv_length(fa, h) - 2.0, "当たり" if ok["T3"] else "外れ"))
    z = energy_defect(64, 0.0, False)
    fin = np.isfinite(energy_defect(64, 1e-3, True)[0]) and np.isfinite(tv_length(f, h)) and np.isfinite(var_curv(H, h)).all()
    ok["T4"] = z[1] == 0.0 and bool(fin)
    print("(T4) 流束 0 で ΔE = %.1e。通し：有限 %s  %s" % (z[1], bool(fin), "当たり" if ok["T4"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


PHASES = ((0.0137, -0.0071), (0.0041, 0.0113), (0.0293, -0.0019))


def main():
    global CX, CY
    hit = {}
    ns = (64, 128, 256, 512)
    okS1, okS2 = True, True
    for px, py in PHASES:
        CX, CY = 0.5 + px, 0.5 + py
        ev, eh, sp, tv = [], [], [], []
        for n in ns:
            h = 1.0 / n
            H, xc = column_heights(n)
            sel = np.abs(xc - CX) <= 0.6 * RC
            kv, kh = var_curv(H, h), hf_curv(H, h)
            ev.append(float(np.abs(kv - 1.0 / RC)[sel].max()))
            eh.append(float(np.abs(kh - 1.0 / RC)[sel].max()))
            sp.append(float(kv[sel].max() - kv[sel].min()))
            tv.append(tv_length(fractions(n), h) / (2.0 * math.pi * RC) - 1.0)
        ov = [math.log2(ev[i] / ev[i + 1]) for i in range(3)]
        oh = [math.log2(eh[i] / eh[i + 1]) for i in range(3)]
        print("(S1) 中心のずれ (%.4f, %.4f)：変分の曲率の誤差 %s（次数 %s）｜ 高さ関数の曲率の誤差 %s（次数 %s）｜ 変分の曲率のばらつき %s" % (
            px, py, "・".join("%.2e" % e for e in ev), "・".join("%.2f" % o for o in ov), "・".join("%.2e" % e for e in eh), "・".join("%.2f" % o for o in oh), "・".join("%.2e" % e for e in sp)))
        print("(S2) 同：(36-B) の長さの相対の誤差 %s" % "・".join("%.4f" % e for e in tv), flush=True)
        okS1 = okS1 and all(1.7 <= o <= 2.3 for o in ov[1:])
        okS2 = okS2 and abs(tv[3]) >= 0.01 and abs(tv[2]) / abs(tv[3]) <= 1.5
    CX, CY = 0.5 + PHASES[0][0], 0.5 + PHASES[0][1]
    hit["S1"], hit["S2"] = okS1, okS2
    d0 = [energy_defect(64, t, False)[0] for t in (1e-2, 5e-3, 2.5e-3)]
    d1 = [energy_defect(64, t, True)[0] for t in (1e-2, 5e-3, 2.5e-3)]
    o0 = [math.log2(d0[i] / d0[i + 1]) for i in (0, 1)]
    o1 = [math.log2(d1[i] / d1[i + 1]) for i in (0, 1)]
    print("(S3) エネルギーの収支の相対の差 |ΔE + W| / |W|（τ = 1e-2・5e-3・2.5e-3）：始めの状態の ψ %s（次数 %s）｜ 中間の状態の ψ %s（次数 %s）" % (
        "・".join("%.2e" % x for x in d0), "・".join("%.2f" % o for o in o0), "・".join("%.2e" % x for x in d1), "・".join("%.2f" % o for o in o1)))
    hit["S3"] = all(0.8 <= o <= 1.2 for o in o0) and all(1.7 <= o <= 2.3 for o in o1)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def follow():
    taus = (4e-5, 2e-5, 1e-5)
    n = 64
    h = 1.0 / n
    x = (np.arange(n) + 0.5) * h
    a = np.random.default_rng(3).standard_normal(4)
    Q = sum(a[k] * np.sin(2 * np.pi * (k + 1) * (x + 0.5 * h) + k) for k in range(4))
    dmax = float(np.abs(taus[0] * (Q - np.roll(Q, 1)) / h).max() / h)
    d0 = [energy_defect(n, t, False)[0] for t in taus]
    d1 = [energy_defect(n, t, True)[0] for t in taus]
    o0 = [math.log2(d0[i] / d0[i + 1]) for i in (0, 1)]
    o1 = [math.log2(d1[i] / d1[i + 1]) for i in (0, 1)]
    print("(S3') max|ΔH|/h = %.3f（τ = 4e-5）。相対の差：始めの状態の ψ %s（次数 %s）｜ 中間の状態の ψ %s（次数 %s）" % (
        dmax, "・".join("%.2e" % v for v in d0), "・".join("%.2f" % o for o in o0), "・".join("%.2e" % v for v in d1), "・".join("%.2f" % o for o in o1)))
    ok = dmax <= 0.1 and all(0.8 <= o <= 1.2 for o in o0) and all(1.7 <= o <= 2.3 for o in o1)
    print("まとめ：(S3') %s" % ("当たり" if ok else "外れ"))


if __name__ == "__main__":
    if "--tools" in sys.argv:
        tools()
    elif "--follow" in sys.argv:
        follow()
    else:
        main()
