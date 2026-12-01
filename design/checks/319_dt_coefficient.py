"""design/319 19 節（#420、B の判断 2026-12-01）：異なる Δt の解の差から、Δt に比例する成分の係数を出し、その h への依存で
(a) hΔt 型／(b) Δt 型／(c) 係数が増える／(0) 2 次／「定まらない」に分ける、読みの参照の実装。numpy だけ（ソルバーは動かさない）。
A の読みの道具は、同じ入力で、同じ語を返すこと。

入力（格子ごと）：同じ時刻 T の場 u_k（Δt_k = Δt₀/2^k、k = 0..3。場は、読む領域・成分に切った 1 次元の配列でよい）、重み（L2 用。省けば一様）、
       雑音の床（解法の許容誤差を 1/10 にした本との差のノルム。省けば 0）
量    d_k = u_k − u_{k+1}（k = 0, 1, 2）。模型 u(Δt) = u_∞ + a Δt + b Δt²。
      a⁽⁰⁾ = 2 (4 d₁ − d₀)/Δt₀、 a⁽¹⁾ = 4 (4 d₂ − d₁)/Δt₀、 b⁽⁰⁾ = (8/3)(d₀ − 2 d₁)/Δt₀²、 b⁽¹⁾ = (32/3)(d₁ − 2 d₂)/Δt₀²
      φ = ‖a⁽¹⁾‖ (Δt₀/8) / ‖d₂‖（最も細かい差のうち、Δt に比例する成分の割合）
格子ごとの語（上から順に当てる）
  NOISE     ‖d₂‖ < 30 × 床
  LINEAR    φ > 0.1、かつ ‖a⁽⁰⁾ − a⁽¹⁾‖ ≤ 0.2 ‖a⁽¹⁾‖        （Δt に比例する成分があり、係数 a = a⁽¹⁾ が読める）
  QUADRATIC φ ≤ 0.1、かつ ‖b⁽⁰⁾ − b⁽¹⁾‖ ≤ 0.2 ‖b⁽¹⁾‖        （Δt に比例する成分は、最も細かい差の 1 割以下：2 次）
  UNSETTLED それ以外
2 つの格子（粗 N₁、細 N₂ = 2 N₁。同じ Δt の列・同じ T）の語
  両方 QUADRATIC                         → "(0) 2 次"
  両方 LINEAR、s = ‖a(N₁)‖/‖a(N₂)‖：  s ≥ 1.6 → "(a) hΔt 型"、 0.7 ≤ s ≤ 1.4 → "(b) Δt 型"、 s < 0.7 → "(c) 係数が増える"、
                                         1.4 < s < 1.6 → "確かめられない（線の間）"
  それ以外（片方が NOISE・UNSETTLED、LINEAR と QUADRATIC の組）→ "定まらない"（どちらの格子の、どの語かを併記）

自己試験（期待は、このコミットに固定して push してから流す）。合成の場：u_k = u_∞ + a Δt_k + b Δt_k²（+ 乱れ）、N₁ = 32、N₂ = 64
  (D1) a ∝ h（a = h g）、b = O(1)                  → (a) hΔt 型、s = 2.00
  (D2) a が h に依らない                           → (b) Δt 型、s = 1.00
  (D3) a ∝ 1/h                                     → (c) 係数が増える
  (D4) a = 0                                       → (0) 2 次
  (D5) a ∝ h^0.6（s = 1.52）                        → 確かめられない（線の間）
  (D6) 細かい格子だけ、Δt ごとに符号の変わる乱れ（大きさは d₂ の程度） → 定まらない（細：UNSETTLED）
  (D7) 床が ‖d₂‖ の 1/10                           → 定まらない（NOISE）
  (D8) 粗い格子は a = 0、細かい格子は a ≠ 0        → 定まらない（QUADRATIC と LINEAR）
  (D9) 変異：φ の線を見ない読み（常に LINEAR として s を読む）は、(D4) で "(b)" か "(a)" を返す（参照の実装は "(0)"）ことを確かめる

結果（期待のコミット 97b1bb9 の後）：(D1)〜(D9) は全て当たり（(D1) s = 2.00、(D2) s = 1.00、(D5) s = 1.52、(D9) の変異は (b) を返す）。

実行：python design/checks/319_dt_coefficient.py
"""

import numpy as np


def norm(x, w=None, kind="max"):
    x = np.abs(np.asarray(x, float))
    if kind == "max":
        return float(x.max())
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    return float(np.sqrt((w * x * x).sum()))


def grid_word(fields, dt0, floor=0.0, w=None, kind="max"):
    """fields: [u_0, u_1, u_2, u_3] at dt0, dt0/2, dt0/4, dt0/8. Returns (word, a_field, details)."""
    d = [np.asarray(fields[k], float) - np.asarray(fields[k + 1], float) for k in range(3)]
    a0, a1 = 2.0 * (4.0 * d[1] - d[0]) / dt0, 4.0 * (4.0 * d[2] - d[1]) / dt0
    b0, b1 = (8.0 / 3.0) * (d[0] - 2.0 * d[1]) / dt0**2, (32.0 / 3.0) * (d[1] - 2.0 * d[2]) / dt0**2
    nd2 = norm(d[2], w, kind)
    info = {"d": [norm(x, w, kind) for x in d], "a": norm(a1, w, kind), "b": norm(b1, w, kind)}
    if nd2 < 30.0 * floor or nd2 == 0.0:
        return "NOISE", a1, info
    phi = norm(a1, w, kind) * dt0 / 8.0 / nd2
    info["phi"] = phi
    na, nb = norm(a1, w, kind), norm(b1, w, kind)
    info["a_mismatch"] = norm(a0 - a1, w, kind) / na if na > 0 else float("inf")
    info["b_mismatch"] = norm(b0 - b1, w, kind) / nb if nb > 0 else float("inf")
    if phi > 0.1 and info["a_mismatch"] <= 0.2:
        return "LINEAR", a1, info
    if phi <= 0.1 and info["b_mismatch"] <= 0.2:
        return "QUADRATIC", a1, info
    return "UNSETTLED", a1, info


def classify(coarse, fine, dt0, floors=(0.0, 0.0), weights=(None, None), kind="max"):
    """coarse, fine: the four fields of the two grids (N and 2N), the same dt list and the same time."""
    wc, ac, ic = grid_word(coarse, dt0, floors[0], weights[0], kind)
    wf, af, i_f = grid_word(fine, dt0, floors[1], weights[1], kind)
    out = {"coarse": wc, "fine": wf, "info": (ic, i_f)}
    if wc == wf == "QUADRATIC":
        out["word"] = "(0) 2 次"
    elif wc == wf == "LINEAR":
        s = ic["a"] / i_f["a"]
        out["s"] = s
        out["word"] = "(a) hΔt 型" if s >= 1.6 else "(b) Δt 型" if 0.7 <= s <= 1.4 else "(c) 係数が増える" if s < 0.7 \
            else "確かめられない（線の間）"
    else:
        out["word"] = "定まらない（粗：%s、細：%s）" % (wc, wf)
    return out


def _synthetic(n, a_scale, b_scale, dt0, rng=None, jitter=0.0):
    x = (np.arange(4 * n) + 0.5) / (4 * n)
    g, q, base = np.sin(2 * np.pi * x) + 0.3, np.cos(4 * np.pi * x) + 0.5, np.sin(6 * np.pi * x)
    out = []
    for k in range(4):
        dt = dt0 / 2**k
        u = base + a_scale * g * dt + b_scale * q * dt * dt
        if jitter:
            u = u + jitter * (-1) ** k * rng.standard_normal(x.size)
        out.append(u)
    return out


def self_test():
    dt0 = 1.0 / 512
    rng = np.random.default_rng(3)
    ok = True

    def check(name, got, want, extra=""):
        nonlocal ok
        good = got["word"].startswith(want)
        ok = ok and good
        print("%s %s  %s %s" % (name, "当たり" if good else "外れ", got["word"], extra))
        return got

    h1, h2 = 1.0 / 32, 1.0 / 64
    r = check("(D1)", classify(_synthetic(32, h1, 1.0, dt0), _synthetic(64, h2, 1.0, dt0), dt0), "(a)")
    print("     s = %.2f" % r["s"])
    r = check("(D2)", classify(_synthetic(32, 0.02, 1.0, dt0), _synthetic(64, 0.02, 1.0, dt0), dt0), "(b)")
    print("     s = %.2f" % r["s"])
    check("(D3)", classify(_synthetic(32, 0.001 / h1, 1.0, dt0), _synthetic(64, 0.001 / h2, 1.0, dt0), dt0), "(c)")
    check("(D4)", classify(_synthetic(32, 0.0, 1.0, dt0), _synthetic(64, 0.0, 1.0, dt0), dt0), "(0)")
    r = check("(D5)", classify(_synthetic(32, h1**0.6, 1.0, dt0), _synthetic(64, h2**0.6, 1.0, dt0), dt0), "確かめられない")
    print("     s = %.2f" % r["s"])
    fine = _synthetic(64, 0.02, 1.0, dt0)
    d2 = np.abs(fine[2] - fine[3]).max()
    check("(D6)", classify(_synthetic(32, 0.02, 1.0, dt0), _synthetic(64, 0.02, 1.0, dt0, rng, jitter=d2), dt0), "定まらない", "")
    check("(D7)", classify(_synthetic(32, 0.02, 1.0, dt0), fine, dt0, floors=(0.0, d2 / 10.0)), "定まらない")
    check("(D8)", classify(_synthetic(32, 0.0, 1.0, dt0), fine, dt0), "定まらない")
    # (D9) the mutant that ignores the phi line
    c, f = _synthetic(32, 0.0, 1.0, dt0), _synthetic(64, 0.0, 1.0, dt0)
    ac = norm(grid_word(c, dt0)[1])
    af = norm(grid_word(f, dt0)[1])
    s = ac / af if af > 0 else float("nan")
    mutant = "(a)" if s >= 1.6 else "(b)" if 0.7 <= s <= 1.4 else "other"
    good = mutant in ("(a)", "(b)")
    ok = ok and good
    print("(D9) %s  変異（φ を見ない）は (D4) の入力に %s を返す（s = %.3g）。参照の実装は (0)" % ("当たり" if good else "外れ", mutant, s))
    print("全て当たり" if ok else "外れあり")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if self_test() else 1)
