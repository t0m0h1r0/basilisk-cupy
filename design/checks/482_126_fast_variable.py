"""#482 順 126（B 7463296612。行：G2・G7）：界面のセルの速い変化を、変数・式の取り方で無くせるか（構造の整理まで）。#518 の 89 節。門つき（`_template.entry10`）。
**新しい方式の候補は出していない**：(2) の「在る・無い」を言う為に、運ぶ値の重みを替えた式を、模型の上で 1 回比べるだけ。格子・質量は試作（MAC・VOF）を呼んで読んだ物（`482_125_source.py` の `BandF`）：**CCD ではない**。
模型：88 節の帯の並進（Y7 の型、N = 32、a = 0、提供側の値）の、**拘束なし**（運ぶ項だけ：u・v の線ごとの 1 次元の式。88 節で、提供側の値の低下は、拘束なしでも同じと分かった）。
式（89.1 節。制御体積 i、1 ステップ。`m₀ → m₁`、`q = m u`）
  保存の形：`m₁u₁ − m₀u₀ = F_{i−1} v_{i−1} − F_i v_i`（F：1 ステップの質量の流束、v_i：制御体積 i が下流へ渡す値＝そのステップの間の、制御体積 i の速度の「平均」）。
  `v = λ u₀ + (1 − λ) u₁` と書いた時の重み λ（`x = m₁/m₀`）：
    幾何（#507 の形＝ (A1m)）：`λ = √m₀/(√m₀ + √m₁) = 1/(1 + √x)`。エネルギーの恒等式を閉じる、ただ 1 つの平均（補題 126-1）。
    対数（運動量と質量がステップの中で時間の 1 次式である時の、`q(t)/m(t)` の厳密な時間平均）：`λ = −1/(x − 1) + x ln x/(x − 1)²`。
    算術（運動量に中点則：`v = (q₀ + q₁)/(m₀ + m₁)` ＝ 83 節の q の形）：`λ = 1/(1 + x)`。
  速い変数（89.1 節）：重い相が入って来る軽い制御体積の速度。入る値 c・出る流束が小さい時 `u(t) − c = (u₀ − c) m₀/m(t)`。1 ステップで質量が `1 + a` 倍（`a ≈ C ×（密度比 − 1）`）。
    幾何の平均と、厳密な時間平均の差：`φ(a) = 1/√(1 + a) − ln(1 + a)/a`（`u₀ − c = 1` あたり）。小さい a で `a²/24`、a ≈ 20〜30 で最大 0.066、大きい a で `1/√a`。
道具の行（`--tools`）
  (K1) この台本の「幾何」の式が、`482_125_source.py` の `BandF.step(…, constrained=False)`（(A1m)・拘束なし）と同じ写像（密度比 100・1e3、C = 1/4・1/16、全てのステップ：差 ≤ 1e-9）。
  (K2) 「対数」の重みの式が、`(q₀ + θΔq)/(m₀ + θΔm)` の θ ∈ [0, 1] の数値の積分（Gauss 64 点）と合う（x = 1.001・2・30・1001：差 ≤ 1e-10。式の誤りなら 1e-2 の程度）。x → 1 で 1/2。
  (K3) 補題 126-1 の代数：乱数の `(m₀, m₁, u₀, u₁)` 1000 組で、恒等式 `½m₁u₁² − ½m₀u₀² = v(m₁u₁ − m₀u₀) − ½v²(m₁ − m₀)` の残りが、幾何の重みで ≤ 1e-12（相対）、対数・算術の重みで ≥ 1e-4 の組が在る。
  (S1 感度) 次数の物差しが 1 次を見る：重みを λ = 0（`v = u₁`：陰的 Euler の型）にすると、逐次の差の比（密度比 10、C = 1/8 → 1/16 → 1/32）が 3 以下。
  (M0) 最小の組（印字）：密度比 100。φ の測った値、3 つの重みの比の並び・1 ステップのノルム。
見込み：下の PRED。**段 1（このコミット）は、代数の見込み Y0 だけ。M0 の後、段 2 で、残りを足して固定する。**

実行の記録
  （流した後に書く）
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
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(os.path.dirname(_here)))
from _template import entry10  # noqa: E402

_spec = importlib.util.spec_from_file_location("p125", os.path.join(_here, "482_125_source.py"))
P125 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P125)
TY = "帯の並進（試作の格子・質量。a = 0）・運ぶ項だけ（拘束なし）・提供側の値"
FIX = {"配置": "Y7 の型（帯の幅 N/4・U = (1, 0)・周期・格子にそろう平らな帯）1 つ", "格子": "N = 32（固定）", "波数": "m = 4", "帯の位置": "a = 0", "拘束": "なし（運ぶ項だけ。u・v の線ごと）",
       "運ぶ値": "提供側", "読む時刻": "帯が 1 セル進んだ時刻", "擾乱": "線形。L・S"}

TOOLS = {
    "K1": {"長さ": "N = 32、C = 1/4・1/16、全てのステップ"},
    "K2": {"長さ": "該当しない：式と数値の積分"},
    "K3": {"長さ": "該当しない：乱数 1000 組の代数"},
    "S1 感度": {"長さ": "N = 32、C = 1/8・1/16・1/32、1 セル"},
    "M0": {"長さ": "N = 32、密度比 100、C = 1/2〜1/512（印字だけ）"},
}

PRED = {
    "Y0（補題 126-1）エネルギーの恒等式を閉じる「平均」は、√質量の重み（幾何）だけ": {
        "線": "乱数の `(m₀, m₁, u₀, u₁)` 2000 組（質量の比 1e-3〜1e3）：恒等式を v について解いた 2 つの根が、`(√m₀u₀ + √m₁u₁)/(√m₀ + √m₁)` と `(√m₁u₁ − √m₀u₀)/(√m₁ − √m₀)` に、相対 1e-9 以内で一致。"
              "2 つ目の根は、`u₀`・`u₁` の重みの符号が逆（平均ではない）",
        "見積もり": "恒等式は v の 2 次方程式 `½(m₁ − m₀)v² − (m₁u₁ − m₀u₀)v + ½(m₁u₁² − m₀u₀²) = 0`：判別式は `m₀m₁(u₁ − u₀)²`（89.2 節）",
        "感度": "S1 感度",
        "時刻": "該当しない（1 ステップの代数）",
        "退化": "`|m₁ − m₀| ≤ 1e-6 m₀` または `|u₁ − u₀| ≤ 1e-6` の組は読まない",
        "床": "該当しない：代数の残りを読む行",
        "型": [TY],
        "固定": "無い：制御体積 1 つの代数で、配置に依らない",
        "軸": {"質量の比": [1e-3, 1e3]},
        "最小": {TY: "該当しない：見積もりではなく、補題（2 次方程式の根）"},
    },
}


def lam(kind, m0, m1):
    """`v = λ u₀ + (1 − λ) u₁` の重み λ（配列）。"""
    x = m1 / m0
    if kind == "geo":
        return 1.0 / (1.0 + np.sqrt(x))
    if kind == "arith":
        return 1.0 / (1.0 + x)
    if kind == "ie":
        return np.zeros_like(x)
    d = x - 1.0
    small = np.abs(d) < 1e-5
    ds = np.where(small, 1.0, d)
    out = -1.0 / ds + x * np.log(x) / (ds * ds)
    return np.where(small, 0.5 - d / 6.0, out)


def phi(a, p=1.0):
    """幾何の平均 − 厳密な時間平均（`u₀ − c = 1`。`u(t) = (1 + a t)^{−p}`）。"""
    u1 = (1.0 + a) ** (-p)
    ut = (1.0 + math.sqrt(1.0 + a) * u1) / (1.0 + math.sqrt(1.0 + a))
    ub = math.log(1.0 + a) / a if abs(p - 1.0) < 1e-12 else ((1.0 + a) ** (1.0 - p) - 1.0) / (a * (1.0 - p))
    return ut - ub


def step_u(B, k, kind):
    """運ぶ項だけ・提供側・保存の形の 1 ステップ（速度 u の上、4n × 4n）。返す：(写像, m₀, m₁)。"""
    n = B.n
    m0, m1, F = B.mass(k), B.mass(k + 1), B.flux(k)
    T = np.zeros((4 * n, 4 * n))
    I = np.eye(n)
    Rm = np.roll(I, 1, axis=0)                                            # (Rm w)_i = w_{i−1}
    for b in range(4):
        sl = slice(b * n, (b + 1) * n)
        la = lam(kind, m0[sl], m1[sl])
        G = np.diag(F[sl]) - Rm @ np.diag(F[sl])                          # (G v)_i = F_i v_i − F_{i−1} v_{i−1}
        T[sl, sl] = np.linalg.solve(np.diag(m1[sl]) + G @ np.diag(1.0 - la), np.diag(m0[sl]) - G @ np.diag(la))
    return T, m0, m1


def march_u(ratio, C, ic, kind, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    u = B.x0(ic)
    n0 = float(np.linalg.norm(np.sqrt(B.mass(0)) * u))
    for k in range(B.nc):
        u = step_u(B, k, kind)[0] @ u
    return np.sqrt(B.mass(B.nc)) * u / n0                                # 1 セル進んだ配置のまま比べる（どの C でも同じ配置）


def seq(ratio, ic, kind, Cs):
    xs = [march_u(ratio, C, ic, kind) for C in Cs]
    return [float(np.linalg.norm(xs[j] - xs[j + 1])) for j in range(len(Cs) - 1)]


def norm_max(ratio, C, kind, n=32, m=4):
    B = P125.get(n, ratio, m, C)
    w = 0.0
    for k in range(B.nc):
        T, m0, m1 = step_u(B, k, kind)
        w = max(w, float(np.linalg.norm(np.sqrt(m1)[:, None] * T / np.sqrt(m0)[None, :], 2)))
    return w


def phi_meas(ratio, C, sub=256, n=32, m=4):
    """重い相が入り始める軽い制御体積（v の線、縁の 1 つ先）で：(A1m) の段の値 − 細かい刻みの解の時間平均。返す：(測った φ, a, 式の φ)。"""
    B, Bf = P125.get(n, ratio, m, C), P125.get(n, ratio, m, C / sub)
    i = 2 * n + 3 * n // 8                                                # vc の線の、帯の前の縁の 1 つ先
    m0, m1 = B.mass(0), B.mass(1)
    u = np.zeros(4 * n)
    u[i] = 1.0
    u1 = step_u(B, 0, "geo")[0] @ u
    la = lam("geo", m0, m1)[i]
    ut = la * 1.0 + (1.0 - la) * u1[i]
    acc, uf = 0.0, u.copy()
    for j in range(sub):
        un = step_u(Bf, j, "geo")[0] @ uf
        acc += 0.5 * (uf[i] + un[i])                                      # 細かい刻みの中の値（台形）
        uf = un
    a = m1[i] / m0[i] - 1.0
    p = ratio / (ratio - 1.0)
    return ut - acc / sub, a, phi(a, p)


def rat(d):
    return [d[j] / d[j + 1] if d[j + 1] > 0 else float("inf") for j in range(len(d) - 1)]


def _r(v):
    return "・".join("%.2f" % x for x in v)


CS = tuple(2.0 ** -j for j in range(1, 10))


def tools():
    ok = {}
    w = 0.0
    for ratio in (100.0, 1e3):
        for C in (0.25, 0.0625):
            B = P125.get(32, ratio, 4, C)
            for k in range(B.nc):
                T, m0, m1 = step_u(B, k, "geo")
                Pg = B.step(k, 1.0, "A1m", constrained=False)
                w = max(w, float(np.abs(np.sqrt(m1)[:, None] * T / np.sqrt(m0)[None, :] - Pg).max()))
    ok["K1"] = w <= 1e-9
    print("(K1) 「幾何」の式（保存の形）− `BandF` の (A1m)・拘束なし：差の最大 %.1e  %s" % (w, "当たり" if ok["K1"] else "外れ"))
    xg, wg = np.polynomial.legendre.leggauss(64)
    th, wt = 0.5 * (xg + 1.0), 0.5 * wg
    d2 = 0.0
    for x in (1.001, 2.0, 30.0, 1001.0):
        for (u0, u1) in ((1.0, 0.0), (0.3, -1.7)):
            m0_, m1_ = 1.0, x
            q0, q1 = m0_ * u0, m1_ * u1
            num = float((wt * (q0 + th * (q1 - q0)) / (m0_ + th * (m1_ - m0_))).sum()) if x < 5 else None
            la = float(lam("log", np.array([m0_]), np.array([m1_]))[0])
            if num is None:                                               # 大きい比：積分を区間に分ける
                num = 0.0
                edges = np.concatenate([[0.0], np.logspace(-6, 0, 25)])
                for a_, b_ in zip(edges[:-1], edges[1:]):
                    t = a_ + (b_ - a_) * th
                    num += float(((b_ - a_) * wt * (q0 + t * (q1 - q0)) / (m0_ + t * (m1_ - m0_))).sum())
            d2 = max(d2, abs(la * u0 + (1 - la) * u1 - num))
    lim = float(lam("log", np.array([1.0]), np.array([1.0 + 1e-9]))[0])
    ok["K2"] = d2 <= 1e-10 and abs(lim - 0.5) <= 1e-8
    print("(K2) 「対数」の重みの式 − 数値の積分：差の最大 %.1e。x → 1 の値 %.9f  %s" % (d2, lim, "当たり" if ok["K2"] else "外れ"))
    rng = np.random.default_rng(126)
    res = {"geo": 0.0, "log": 0.0, "arith": 0.0}
    for _ in range(1000):
        m0_, m1_ = 10 ** rng.uniform(-1.5, 1.5, 2)
        u0, u1 = rng.standard_normal(2)
        lhs = 0.5 * m1_ * u1 * u1 - 0.5 * m0_ * u0 * u0
        sc = 0.5 * m1_ * u1 * u1 + 0.5 * m0_ * u0 * u0
        for kind in res:
            la = float(lam(kind, np.array([m0_]), np.array([m1_]))[0])
            v = la * u0 + (1 - la) * u1
            res[kind] = max(res[kind], abs(lhs - (v * (m1_ * u1 - m0_ * u0) - 0.5 * v * v * (m1_ - m0_))) / sc)
    ok["K3"] = res["geo"] <= 1e-12 and res["log"] >= 1e-4 and res["arith"] >= 1e-4
    print("(K3) エネルギーの恒等式の残りの最大（相対。乱数 1000 組）：幾何 %.1e、対数 %.2e、算術 %.2e  %s" % (res["geo"], res["log"], res["arith"], "当たり" if ok["K3"] else "外れ"))
    d = seq(10.0, "S", "ie", (0.125, 0.0625, 0.03125))
    ok["S1 感度"] = d[1] > 0 and d[0] / d[1] <= 3.0
    print("(S1 感度) 重み λ = 0（陰的 Euler の型）・密度比 10・擾乱 S：比 %.2f  %s" % (d[0] / d[1], "当たり" if ok["S1 感度"] else "外れ"))
    for C in (0.25, 0.0625, 0.015625):
        pm, a, pf = phi_meas(100.0, C)
        print("(M0) 密度比 100・C = 1/%d：a = %.3f、測った φ %.5f、式の φ %.5f（比 %.3f）" % (int(round(1 / C)), a, pm, pf, pm / pf))
    for ic in ("L", "S"):
        for kind, nm in (("geo", "幾何（(A1m)）"), ("log", "対数"), ("arith", "算術")):
            d = seq(100.0, ic, kind, CS)
            print("(M0) 密度比 100・擾乱 %s・%s：比（C = 1/2 → … → 1/512）%s｜差 %.2e → %.2e｜1 ステップの質量のノルムの最大（C = 1/4・1/16）%.6f・%.6f"
                  % (ic, nm, _r(rat(d)), d[0], d[-1], norm_max(100.0, 0.25, kind), norm_max(100.0, 0.0625, kind)))
    ok["M0"] = True
    return ok


def main():
    rng = np.random.default_rng(1260)
    worst, opp, n = 0.0, True, 0
    while n < 2000:
        m0_, m1_ = 10 ** rng.uniform(-1.5, 1.5, 2)
        u0, u1 = rng.standard_normal(2)
        if abs(m1_ - m0_) <= 1e-6 * m0_ or abs(u1 - u0) <= 1e-6:
            continue
        n += 1
        A_, B_, C_ = 0.5 * (m1_ - m0_), -(m1_ * u1 - m0_ * u0), 0.5 * (m1_ * u1 * u1 - m0_ * u0 * u0)
        roots = np.sort(np.roots([A_, B_, C_]).real)
        s0, s1 = math.sqrt(m0_), math.sqrt(m1_)
        cand = np.sort([(s0 * u0 + s1 * u1) / (s0 + s1), (s1 * u1 - s0 * u0) / (s1 - s0)])
        worst = max(worst, float(np.abs(roots - cand).max() / max(np.abs(cand).max(), 1e-12)))
        opp = opp and ((-s0) / (s1 - s0)) * (s1 / (s1 - s0)) < 0             # 2 つ目の根の、u₀・u₁ の重みの符号が逆
    hit = worst <= 1e-9 and opp
    print("Y0：恒等式の 2 つの根 − 式の 2 つの値（相対の差の最大、2000 組）%.1e。2 つ目の根の重みの符号が逆：%s  %s" % (worst, opp, "当たり" if hit else "外れ"))
    return {list(PRED)[0]: hit}


if __name__ == "__main__":
    entry10(tools, main, {}, PRED, TOOLS, __file__)
