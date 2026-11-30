"""design/319 の 12 節（V-2）の読みの参照の実装：「伸びない」（`design/198` の 8.8 節の (vii)）を、V-2 の判定の語に当てる。
対照 Q1（既知の時系列）の合成の仕方と、期待する読みを、ここで固定する。ソルバーは動かさない。

入力     種 s1・s2（s2 = 10 s1）の 2 本の、時刻 t と、x の一様性 xu(t)、体積率の変化 df(t)。雑音の水準 n0（種 0 の本の、最初の区間の xu の最大）。
(vii)    1. 絶対の条件：2 本とも、全ての時刻で xu ≤ 1e-6 かつ df ≤ 1e-6。
         2. 床つきの g：区間 8 等分の最大 m_k を、1e-9 未満は 1e-9 と読んで、g = max_{2 ≤ j < k ≤ 8} m_k/m_j。2 本の大きい方。
         3. 種に依らない成長：2 本とも σ > 0.05（ln m_k〔床なし、k = 2..8〕の、区間の中心の時刻への最小二乗の傾き）、
            2 本の σ の差が大きい方の 20 % 以内、m_k(s2)/m_k(s1) が k = 2..8 の全てで 3〜30。
         前提：種つきの本の m_1 ≥ 30 n0 かつ > 0（満たさなければ INVALID）。n0 > 1e-9 の配置は、種つきの本を流さない。
V-2 の読み（12.5 節）
   絶対の条件を超える                 → 「絶対の条件を超える」  （悪い側の外れ → 止める）
   g > 1.5 かつ 種に依らない成長あり   → 「伸びる」              （悪い側の外れ → 止める）
   g ≤ 1.5 かつ 種に依らない成長なし   → 「伸びない」            （要件の内）
   それ以外（g と成長の読みが食い違う） → 「食い違い」            （確かめられない。値を書いて F に上げる）
   前提を満たさない                   → 「INVALID」             （種を 10 倍にして 1 回だけ流し直す。それでも満たさなければ、確かめられない）

対照 Q1 の合成（測定の前に固定）
   n0 = 1e-11。種 s1 = max(1e-12, 100 n0) = 1e-9、s2 = 1e-8。t ∈ [0, 8]、800 点。
   xu(t) = s e^{σ t} + n0 × u(t)、u は [0.7, 1.9] の一様乱数（種 20261130 + 本の番号）。df = xu × 1e-3。
   率 σ = 0・0.02・0.05・0.1・0.5・2。
   期待する読み：σ = 0・0.02 →「伸びない」、σ = 0.1・0.5 →「伸びる」、σ = 2 →「絶対の条件を超える」。σ = 0.05 は境で、読みを記録するだけ。

実行：python design/checks/319_v2_reading.py
"""

import numpy as np

ABS, FLOOR, G_MAX, SIGMA_MIN = 1e-6, 1e-9, 1.5, 0.05


def intervals(t, x, t_end):
    edges = np.linspace(0.0, t_end, 9)
    m = np.array([x[(t >= edges[k]) & (t <= edges[k + 1])].max() for k in range(8)])
    return m, 0.5 * (edges[:-1] + edges[1:])


def floored_g(m):
    mf = np.maximum(m, FLOOR)
    return max(mf[k] / mf[j] for j in range(1, 8) for k in range(j + 1, 8))


def slope(m, tc):
    return float(np.polyfit(tc[1:], np.log(m[1:]), 1)[0])


def verdict(run1, run2, n0, t_end=8.0):
    """run = (t, xu, df) for the seeds s1 and s2 = 10 s1. Returns (the reading, the details)."""
    out = {}
    ms = []
    for name, (t, xu, df) in (("s1", run1), ("s2", run2)):
        m, tc = intervals(t, xu, t_end)
        ms.append(m)
        out[name] = dict(m=m, g=floored_g(m), sigma=slope(m, tc), abs_ok=bool(xu.max() <= ABS and df.max() <= ABS), valid=bool(m[0] > 0 and m[0] >= 30 * n0))
    if not (out["s1"]["valid"] and out["s2"]["valid"]):
        return "INVALID", out
    if not (out["s1"]["abs_ok"] and out["s2"]["abs_ok"]):
        return "絶対の条件を超える", out
    g = max(out["s1"]["g"], out["s2"]["g"])
    s1, s2 = out["s1"]["sigma"], out["s2"]["sigma"]
    ratio = ms[1][1:] / ms[0][1:]
    grow = bool(s1 > SIGMA_MIN and s2 > SIGMA_MIN and abs(s1 - s2) <= 0.2 * max(s1, s2) and ratio.min() >= 3 and ratio.max() <= 30)
    out["g"], out["seed_independent_growth"] = g, grow
    if g <= G_MAX and not grow:
        return "伸びない", out
    if g > G_MAX and grow:
        return "伸びる", out
    return "食い違い", out


def synthetic(sigma, seed, k, n0=1e-11, t_end=8.0):
    t = np.linspace(0.0, t_end, 800)
    rng = np.random.default_rng(20261130 + k)
    xu = seed * np.exp(sigma * t) + n0 * rng.uniform(0.7, 1.9, t.size)
    return t, xu, 1e-3 * xu


if __name__ == "__main__":
    n0 = 1e-11
    s1 = max(1e-12, 100 * n0)
    expected = {0.0: "伸びない", 0.02: "伸びない", 0.05: None, 0.1: "伸びる", 0.5: "伸びる", 2.0: "絶対の条件を超える"}
    print("対照 Q1：種 %.0e・%.0e、雑音 %.0e" % (s1, 10 * s1, n0))
    for sigma, want in expected.items():
        v, d = verdict(synthetic(sigma, s1, 1), synthetic(sigma, 10 * s1, 2), n0)
        print("  率 %-5g 読み %-12s 期待 %-12s g %.3f・%.3f σ %.3f・%.3f" % (sigma, v, want or "（記録）", d["s1"]["g"], d["s2"]["g"], d["s1"]["sigma"], d["s2"]["sigma"]))
        assert want is None or v == want, (sigma, v, want)
    # the seed below the noise: the precondition must reject it
    v, _ = verdict(synthetic(0.1, 1e-12, 3), synthetic(0.1, 1e-11, 4), n0)
    print("  種 1e-12・1e-11（雑音の下）、率 0.1：読み %s（期待 INVALID）" % v)
    assert v == "INVALID"
    print("ok")
