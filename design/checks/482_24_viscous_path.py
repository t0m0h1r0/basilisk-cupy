"""#482 順 24（粘性の経路）：帯の誤差が、粘性の項を通じて内部にどう届くか。1 次元（界面に垂直な向き）・周期・定常の小さい模型。

理論（設計の文の 9 節）  誤差の式 (μ e′)′ = (δF)′（δF は帯の中の、離散の応力の誤差。流束の形なので、正味の運動量の源は 0）。
    内部に届くのは、**J = ∫_帯 (δF/μ) dy**（帯を横切る、ひずみの誤差の和 = 帯の両端の間の速度の差の誤差）。J の次数が、内部の次数。
    2 点の応力 τ_f = μ_f (u_{j+1} − u_j)/h では、J は「帯の抵抗 Σ h/μ_f と、正しい抵抗 ∫ dy/μ の差」× 応力。
    界面のあるセルの μ_f を、抵抗の形（線の割合 θ での調和平均：h/μ_f = θh/μ₁ + (1 − θ)h/μ₂）にすれば、抵抗が厳密で、J は 2 点の差分の誤差だけ。
模型  y ∈ [0, 1) 周期、相 1 は [α, β) = [0.3137, 0.7391)（格子にそろえない）、粘度比 55（μ₁ = 1、μ₂ = 1/55）。
      正しい解：応力 τ = cos 2πy + 0.5 sin 4πy + c（滑らか。c は u が周期になるように）、u′ = τ/μ（u は連続で、界面で折れる）、外力 f = −τ′。
      離散：未知数はセルの中心、応力は 2 点。界面を含む「中心から中心」の区間の μ_f を 4 通り：
        arith：線の割合での算術平均。 harm：線の割合での調和平均（抵抗の形）。 harm+δ：調和平均で、界面の位置に 8h² の誤差。 vof：隣の 2 セルの体積率の平均での算術平均。
読む量  内部（界面から 1/16 以上）の誤差の最大（平均を引いて比べる）と、次数。J の見積もり Σ_界面 τ(ξ) × (h/μ_f − 正しい抵抗) との比（定数になるか）。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 粘度比 1：4 通りとも同じ解（差 1e-12）、誤差の次数（256 → 512）が [1.8, 2.2]。
    (T2) harm の抵抗の差 h/μ_f − ∫dy/μ が丸め（1e-14）。arith は丸めにならない。
    (T3) 離散の式の残差が丸め、解が有限（粘度比 55、4 通り。値は出さない）。
  〔最初の `--tools` は (T1) が外れ（誤差の次数 −0.00）：右辺の符号が逆だった（(μu′)′ = τ′ を −τ′ と置いた。台本の作りの誤り）。直した。見込みの固定の前。〕
  1 段目の記録（直した後）：(T1) 解の差 0、次数 2.00。(T2) 抵抗の差 harm 0、arith 1.6e-01。(T3) 残差 3.8e-12。

2 段目の見込み（道具の行のコミット `bf9e173` の後、実行の前に固定）。粘度比 55、N = 128〜2048、内部 = 界面から 1/16 以上
  (V1) arith（算術平均）：内部の誤差の次数の平均が [0.7, 1.3]（中：J ∝ 応力 × 抵抗の差 ∝ h。界面のセルの中の位置が N ごとに変わるので、組ごとの次数は不規則）。
  (V2) harm（抵抗の形）：全ての組で [1.7, 2.3]（中〜強：抵抗が厳密で、残るのは 2 点の差分の 2 次の誤差）。
  (V3) harm+δ（界面の位置に 8h² の誤差）：全ての組で [1.5, 2.5]（中：J ∝ [1/μ] × 位置の誤差 ∝ h²。1/μ は界面で跳ぶので、位置の誤差が 1 次で効く）。
  (V4) arith：内部の誤差 ÷ J の見積もり が、5 つの N で 1.5 倍の範囲に収まる（中：内部に届くのは J だけ、という法則）。
  記録：vof（体積率の算術平均）。harm+δ ÷ harm の大きさの比。
  外れが教えること：(V1)・(V4) 外れ → 内部の誤差は J では決まらない（法則の誤り）。(V2) 外れ → 抵抗の形でも別の誤差が届く。(V3) が 3 以上 → 位置の誤差は 2 乗でしか効かない（読みより良い）。

2 段目の結果（固定 `e021f86`）：(V1)・(V3)・(V4) 当たり。**(V2) 外れ**（harm の次数 2.37・2.38・1.38・3.18：平均 2.33 だが、組ごとに不規則で、線 [1.7, 2.3] の外）。
  arith：内部の誤差 2.16e-01・1.19e-01・9.45e-03・2.95e-02・1.47e-02（次数の平均 0.97）、内部 ÷ J = 0.45〜0.53。
  harm+δ：1.82e-02 → 8.05e-05（次数 1.88〜2.08）、内部 ÷ J = 0.40〜0.45。N = 2048 で harm（4.82e-06）の 17 倍。
  vof（記録）：次数 0.63〜1.58、内部 ÷ J = 0.43〜0.49。
"""

from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ALPHA, BETA = 0.3137, 0.7391


def setup(visc):
    mu1, mu2 = 1.0, 1.0 / visc
    # c：∫ (τ0 + c)/μ = 0。τ0 = cos 2πy + 0.5 sin 4πy
    T0 = lambda y: np.sin(2 * np.pi * y) / (2 * np.pi) - 0.5 * np.cos(4 * np.pi * y) / (4 * np.pi)     # noqa: E731
    i1 = T0(BETA) - T0(ALPHA)                                    # ∫_相1 τ0
    i2 = (T0(1.0) - T0(0.0)) - i1
    r1, r2 = (BETA - ALPHA) / mu1, (1.0 - BETA + ALPHA) / mu2
    c = -(i1 / mu1 + i2 / mu2) / (r1 + r2)
    return mu1, mu2, c, T0


def tau(y, c):
    return np.cos(2 * np.pi * y) + 0.5 * np.sin(4 * np.pi * y) + c


def u_exact(y, visc):
    """u(y) = ∫_0^y (τ0 + c)/μ（y ∈ [0, 1)）。"""
    mu1, mu2, c, T0 = setup(visc)
    P = lambda t: T0(t) + c * t                                  # noqa: E731
    y = np.asarray(y, float)
    out = (P(np.minimum(y, ALPHA)) - P(0.0)) / mu2
    out += (P(np.clip(y, ALPHA, BETA)) - P(ALPHA)) / mu1
    out += (P(np.maximum(y, BETA)) - P(BETA)) / mu2
    return out


def frac1(a, b, shift=0.0):
    """区間 [a, b]（b − a < 1）の中の、相 1 の長さの割合（周期。界面を外向きに shift だけずらす）。"""
    lo, hi = ALPHA - shift, BETA + shift
    tot = 0.0
    for m in (-1, 0, 1):
        tot += max(0.0, min(b, hi + m) - max(a, lo + m))
    return tot / (b - a)


def solve(n, visc, kind, dfac=8.0):
    mu1, mu2, c, _ = setup(visc)
    h = 1.0 / n
    yc = (np.arange(n) + 0.5) * h
    muf = np.zeros(n)                                            # 面 j：中心 j と j+1 の間（区間 [y_j, y_j + h]）
    dR = np.zeros(n)
    for j in range(n):
        a, b = yc[j], yc[j] + h
        th_true = frac1(a, b)
        Rtrue = h * (th_true / mu1 + (1.0 - th_true) / mu2)
        if kind == "arith":
            muf[j] = th_true * mu1 + (1.0 - th_true) * mu2
        elif kind == "harm":
            muf[j] = h / Rtrue
        elif kind == "harm+d":
            th = frac1(a, b, shift=dfac * h * h)
            muf[j] = 1.0 / (th / mu1 + (1.0 - th) / mu2)
        else:                                                    # vof：セル j・j+1 の体積率の平均
            f = 0.5 * (frac1(a - 0.5 * h, a + 0.5 * h) + frac1(b - 0.5 * h, b + 0.5 * h))
            muf[j] = f * mu1 + (1.0 - f) * mu2
        dR[j] = h / muf[j] - Rtrue
    A = np.zeros((n, n))
    for j in range(n):
        A[j, j] -= (muf[j] + muf[j - 1]) / h**2
        A[j, (j + 1) % n] += muf[j] / h**2
        A[j, j - 1] += muf[j - 1] / h**2
    # 外力：f = −τ′ のセルの平均（流束の形に合わせて、面の τ の差で作る：Σ = 0 が厳密）
    yf = np.arange(n) * h                                        # セルの境 y = j h
    tf = tau(yf, c)
    rhs = (np.roll(tf, -1) - tf) / h                             # (μu′)′ = τ′：セル j で (τ(y_{j+1}) − τ(y_j))/h
    A[0, :] = 1.0                                                # 平均 0 の条件（式 0 を置き換える）
    rhs[0] = 0.0
    u = np.linalg.solve(A, rhs)
    ue = u_exact(yc, visc)
    err = (u - u.mean()) - (ue - ue.mean())
    dist = np.minimum(np.abs(np.mod(yc - ALPHA + 0.5, 1.0) - 0.5), np.abs(np.mod(yc - BETA + 0.5, 1.0) - 0.5))
    resid = float(np.abs((A @ u - rhs)[1:]).max())
    # J の見積もり：界面ごとの τ(ξ) × 抵抗の差（その界面のまわりの面の和）
    J = 0.0
    for xi in (ALPHA, BETA):
        near = np.abs(np.mod(yc + 0.5 * h - xi + 0.5, 1.0) - 0.5) <= 1.5 * h
        J += abs(float(tau(xi, c) * dR[near].sum()))
    return dict(far=float(np.abs(err)[dist >= 1.0 / 16].max()), all=float(np.abs(err).max()), dRmax=float(np.abs(dR).max()), J=J, resid=resid, u=u)


KINDS = ("arith", "harm", "harm+d", "vof")


def tools():
    ok = {}
    r = {k: [solve(n, 1.0, k) for n in (256, 512)] for k in KINDS}
    same = max(float(np.abs(r[k][0]["u"] - r["harm"][0]["u"]).max()) for k in KINDS)
    o = float(np.log2(r["harm"][0]["all"] / r["harm"][1]["all"]))
    ok["T1"] = same <= 1e-12 and 1.8 <= o <= 2.2
    print("(T1) 粘度比 1：4 通りの解の差 %.1e、誤差の次数 %.2f  %s" % (same, o, "当たり" if ok["T1"] else "外れ"))
    h_, a_ = solve(256, 55.0, "harm"), solve(256, 55.0, "arith")
    ok["T2"] = h_["dRmax"] <= 1e-14 and a_["dRmax"] > 1e-6
    print("(T2) 抵抗の差の最大：harm %.1e、arith %.1e  %s" % (h_["dRmax"], a_["dRmax"], "当たり" if ok["T2"] else "外れ"))
    rs = [solve(128, 55.0, k) for k in KINDS]
    ok["T3"] = all(np.isfinite(x["u"]).all() for x in rs) and max(x["resid"] for x in rs) <= 1e-8
    print("(T3) 残差の最大 %.1e、有限  %s" % (max(x["resid"] for x in rs), "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main():
    ns = (128, 256, 512, 1024, 2048)
    hit = {}
    orders, ratios = {}, {}
    for kind in KINDS:
        rs = [solve(n, 55.0, kind) for n in ns]
        o = [float(np.log2(rs[i]["far"] / rs[i + 1]["far"])) for i in range(len(ns) - 1)]
        orders[kind] = o
        ratios[kind] = [r["far"] / r["J"] if r["J"] > 1e-13 else float("nan") for r in rs]
        print("  %-7s 内部の誤差 %s（次数 %s） ｜ J の見積もり %s ｜ 内部 ÷ J：%s" % (
            kind, "・".join("%.2e" % r["far"] for r in rs), "・".join("%.2f" % a for a in o),
            "・".join("%.2e" % r["J"] for r in rs), "・".join("%.2f" % a for a in ratios[kind])))
    hit["V1"] = bool(np.mean(orders["arith"]) >= 0.7 and np.mean(orders["arith"]) <= 1.3)
    hit["V2"] = all(1.7 <= a <= 2.3 for a in orders["harm"])
    hit["V3"] = all(1.5 <= a <= 2.5 for a in orders["harm+d"])
    hit["V4"] = bool(max(ratios["arith"]) / min(ratios["arith"]) <= 1.5)
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    tools() if "--tools" in sys.argv else main()
