"""design/319 19 節（#420、B の判断 2026-12-01）：異なる Δt の解の差から、Δt に比例する成分の係数を出し、その h への依存で
(a) hΔt 型／(b) Δt 型／(c) 係数が増える／(0) 2 次／「定まらない」に分ける、読みの参照の実装。numpy だけ（ソルバーは動かさない）。
A の読みの道具は、同じ入力で、同じ語を返すこと。

入力（格子ごと）：同じ時刻 T の場 u_k（Δt_k = Δt₀/2^k、k = 0..3。場は、読む領域・成分に切った 1 次元の配列でよい）、重み（L2 用。省けば一様）、
       雑音の床（noise_floor。省けば 0）
ノルム：max は絶対値の最大。L2 は、重みつきの二乗平均の平方根 sqrt(Σ w x² / Σ w)（第 2 版）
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

第 2 版（PR #426 の監修・品質保証の判定：要修正）。**期待は、このコミットに固定して push してから流す。**
  L2 の定義を、重みつきの二乗平均の平方根 sqrt(Σ w x² / Σ w) に替えた（第 1 版の sqrt(Σ w x²) は、重みを省くと、点の数が 4 倍になる
  細かい格子で値が 2 倍になり、(a) を (b) に、(b) を (c) に取り違えた：品質保証の重大 1）。重みを省けば一様（一様な格子では、面積の重みと同じ）。
  雑音の床：noise_floor = max(許容誤差を 1/10 にした本との差のノルム, 1e-14 × ‖u₃‖)（差が厳密に 0 になることがある：品質保証の軽微 2）
  時間の誤差の大きさ：time_error = ‖u₀ − u₃‖（Δt₀ の本と、最も細かい本の差。型が読めなくても定義できる）
  大きさの語 size_word（組 X を、基準の組 S-0 と比べる。E は time_error、床は noise_floor。細かい格子 N₂ で）
    基準の E < 30 × 基準の床                         → "読めない（基準が雑音）"
    max(E_X, 30 床_X)/E_基準 ≤ 0.1                    → "小さい"
    E_X ≥ 30 床_X、かつ E_X/E_基準 ≥ 0.3              → "同じ程度以上"
    それ以外                                          → "確かめられない"
  源の読み source_reading（S-1 = 移流を切る、S-2 = 密度比 1 の、大きさの語の組。design/319 の 19.5 節の表 B）
    (小さい, 同じ程度以上) → "輸送（密度の跳びを要らない）"     (小さい, 小さい) → "輸送 × 密度の跳び"
    (同じ程度以上, 小さい) → "移流なしで出る × 密度の跳び"   (同じ程度以上, 同じ程度以上) → "軸で切れない"
    それ以外（どちらかが、確かめられない・読めない・欠け） → "絞れない"
  自己試験の追加
  (D10) L2、点の数が格子の 2 乗（2 次元の数）：(D1) の場 → (a)、s = 2.00。(D2) の場 → (b)、s = 1.00
  (D11) (D10) に、一様な面積の重み h² を渡しても、同じ語・同じ s（相対 1e-12）
  (D12) 変異：L2 を sqrt(Σ x²)（平均しない）にすると、(D10) の 2 つの入力に、(b)・(c) を返す（参照の実装は (a)・(b)）
  (D13) 変異：b の一致の線を外す。入力：a = 0 で、Δt₀ の本だけに大きさ ‖d₀‖ の乱れ。参照の実装は「定まらない（UNSETTLED を含む）」、変異は (0)
  (D14) 変異：φ の線を 0.1 → 0.5。入力：φ = 0.30（Δt に比例する成分が、最も細かい差の 3 割）。参照の実装は (b)、変異は (0)
  (D15) 変異：係数に a⁽⁰⁾ を使う。入力：粗い格子だけ Δt³ の項で ‖a⁽⁰⁾‖ = 1.15 ‖a⁽¹⁾‖、a⁽¹⁾ の比 1.30。参照の実装は (b)（s = 1.30）、変異は「線の間」（s = 1.495）
  (D16) 床：許容誤差を替えた本との差が厳密に 0、‖d₂‖ が 1e-15 ‖u₃‖ → NOISE（床の下限が効く）。床の下限が無ければ NOISE にならないことも確かめる
  (D17) size_word：(E_X, 床_X, E_基準, 床_基準) = (0.05, 0, 1, 0) → 小さい、(0.5, 0, 1, 0) → 同じ程度以上、(5, 0, 1, 0) → 同じ程度以上、
        (0.2, 0, 1, 0) → 確かめられない、(0.05, 0.01, 1, 0)〔30 × 床 = 0.3〕→ 確かめられない、(0.5, 0.1, 1, 0)〔E_X < 30 床〕→ 確かめられない、
        (0.5, 0, 1, 0.1) → 読めない（基準が雑音）
  (D18) source_reading：大きさの語 4 つ + 欠け（None）の、5 × 5 = 25 通りの全てに、5 つの読みのどれかを返す。4 つの決まった組は、上の表のとおり。
        ほかの 21 通りは「絞れない」

結果（第 2 版。期待のコミット 94c1958 の後）：(D1)〜(D18) は全て当たり（(D10) s = 2.00・1.00、(D12) の変異は (b)・(c)、(D13)・(D14) の変異は (0)、
  (D15) s = 1.300 と変異 1.495、(D16) 床 1.0e-14 で NOISE〔下限なしでは UNSETTLED〕、(D18) 決まった組 4・絞れない 21）。

第 3 版（PR #426 の品質保証の再判定：要修正。表 C・D が、読めない型から機構を言う）。**期待は、このコミットに固定して push してから流す。**
  型の比べ types_compare：比べる組の型が、全て (0)・(a)・(b)・(c) のどれかである場合だけ、「同じ」か「変わる」を返す。
    1 つでも読めない型（確かめられない・定まらない・欠け）があれば "型の比べは、しない"
  密度比の走査 scan_reading（S-2〔密度比 1〕・S-3〔密度比 10〕の大きさの語。どちらも、S-0〔密度比 1000〕を基準にした size_word）
    (同じ程度以上, 同じ程度以上) → "密度比を下げても、小さくならない（基準の 0.3 倍以上）"    (小さい, 小さい) → "密度比 10 と 1000 の間で、大きくなる"
    (小さい, 同じ程度以上) → "密度比 1 と 10 の間で、大きくなる"            それ以外（単調でない組、確かめられない、読めない、欠け）→ "絞れない"
  界面を動かす move_reading（帯の領域。S-4 と S-0 の E_t と床）
    どちらかの E_t が 床の 30 倍未満（または欠け）→ "絞れない"。比 R = E_t(S-4)/E_t(S-0)：0.5 ≤ R ≤ 2 → "大きさは変わらない"、
    R > 2 → "大きくなる"、R < 0.5 → "小さくなる"
  自己試験の追加
  (D19) time_error：合成の場（1 つの形 g、a = 0.02、b = 1）で、‖u₀ − u₃‖ が、式 |a (7/8) Δt₀ + b (63/64) Δt₀²| max|g| と相対 1e-10 で一致。
        変異（u₀ − u₁ を使う）の値は、これと 3 割以上違う
  (D20) 場から大きさの語まで：基準は (D19) の場。X の a・b を 0.05 倍 → 小さい、0.5 倍 → 同じ程度以上、0.2 倍 → 確かめられない
        （床は noise_floor(u₃, u₃) = 1e-14 ‖u₃‖）
  (D21) scan_reading：5 × 5 = 25 通り（語 4 つ + 欠け）。決まった組 3 つは上の表のとおり、ほかの 22 通りは「絞れない」
  (D22) move_reading：(E₄, 床₄, E₀, 床₀) = (1, 0, 1, 0) → 変わらない、(3, 0, 1, 0) → 大きくなる、(0.3, 0, 1, 0) → 小さくなる、
        (2, 0, 1, 0)・(0.5, 0, 1, 0) → 変わらない（境を含む）、(1, 0.1, 1, 0)・(1, 0, 1, 0.1)・(None, 0, 1, 0) → 絞れない
  (D23) types_compare：["(b) Δt 型", "(b) Δt 型", "(b) Δt 型"] → 同じ、["(b) Δt 型", "(a) hΔt 型"] → 変わる、
        ["(b) Δt 型", "定まらない（粗：LINEAR、細：UNSETTLED）"]・["(b) Δt 型", "確かめられない（線の間）"]・["(b) Δt 型", None] → 型の比べは、しない

結果（第 3 版。期待のコミット bc0eaf3 の後）：(D1)〜(D23) は全て当たり（(D19) time_error = 4.931236e-05〔式と一致〕、変異は 2.911e-05）。

第 4 版（PR #426 の監修・品質保証の軽微、F の判断）：大きさの語「同じ程度以上」は、基準の 0.3 倍以上の全て（基準より大きい場合を含む）。
  読みの文を、語に合わせた：source_reading の (小さい, 同じ程度以上) は "輸送（密度の跳びを要らない）"（第 3 版までは「密度比に依らない」）、
  scan_reading の (同じ程度以上, 同じ程度以上) は "密度比を下げても、小さくならない（基準の 0.3 倍以上）"（第 3 版は「大きさは同じ程度」）。
  size_note(E_X, E_基準)：比を書く文。比 > 1 なら「基準を超える」を付ける。
  自己試験：(D18)・(D21) の期待の文を、上の文に替えた。(D24) size_note：(0.5, 1) → "基準の 0.5 倍"、(5, 1) → "基準の 5 倍（基準を超える）"
  **期待は、このコミットに固定して push してから流す。**

結果（第 4 版。期待のコミット e51f275 の後）：(D1)〜(D24) は全て当たり。

実行：python design/checks/319_dt_coefficient.py
"""

import numpy as np


def norm(x, w=None, kind="max"):
    x = np.abs(np.asarray(x, float))
    if kind == "max":
        return float(x.max())
    if kind != "L2":
        raise ValueError("kind must be 'max' or 'L2'")
    w = np.ones_like(x) if w is None else np.asarray(w, float)
    return float(np.sqrt((w * x * x).sum() / w.sum()))


ROUND = 1.0e-14


def noise_floor(u3, u3_tight, w=None, kind="max"):
    """The floor of the finest run: the difference to the run with the solver tolerance / 10, not below ROUND x |u3|."""
    u3, u3_tight = np.asarray(u3, float), np.asarray(u3_tight, float)
    return max(norm(u3 - u3_tight, w, kind), ROUND * norm(u3, w, kind))


def time_error(fields, w=None, kind="max"):
    """|u_0 - u_3|: the estimate of the time error of the run at dt0 (defined whatever the word is)."""
    return norm(np.asarray(fields[0], float) - np.asarray(fields[3], float), w, kind)


SMALL, SAME, UNSURE, NOBASE = "小さい", "同じ程度以上", "確かめられない", "読めない（基準が雑音）"


def size_word(e_set, floor_set, e_base, floor_base):
    if e_base < 30.0 * floor_base or e_base == 0.0:
        return NOBASE
    if max(e_set, 30.0 * floor_set) / e_base <= 0.1:
        return SMALL
    if e_set >= 30.0 * floor_set and e_set / e_base >= 0.3:
        return SAME
    return UNSURE


def size_note(e_set, e_base):
    r = e_set / e_base
    return "基準の %.3g 倍" % r + ("（基準を超える）" if r > 1.0 else "")


def source_reading(s1, s2):
    """s1: the size word of S-1 (advection off), s2: of S-2 (density ratio 1); None for a missing set."""
    table = {(SMALL, SAME): "輸送（密度の跳びを要らない）", (SMALL, SMALL): "輸送 × 密度の跳び",
             (SAME, SMALL): "移流なしで出る × 密度の跳び", (SAME, SAME): "軸で切れない"}
    return table.get((s1, s2), "絞れない")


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


READABLE = ("(0)", "(a)", "(b)", "(c)")


def types_compare(words):
    """Compare the types only when every one is (0), (a), (b) or (c)."""
    keys = [w[:3] if isinstance(w, str) else None for w in words]
    if any(k not in READABLE for k in keys):
        return "型の比べは、しない"
    return "同じ" if len(set(keys)) == 1 else "変わる"


def scan_reading(s2, s3):
    """The density-ratio scan: the size words of S-2 (ratio 1) and S-3 (ratio 10), both against S-0 (ratio 1000)."""
    table = {(SAME, SAME): "密度比を下げても、小さくならない（基準の 0.3 倍以上）", (SMALL, SMALL): "密度比 10 と 1000 の間で、大きくなる",
             (SMALL, SAME): "密度比 1 と 10 の間で、大きくなる"}
    return table.get((s2, s3), "絞れない")


def move_reading(e4, floor4, e0, floor0):
    """The moving interface (S-4 against S-0) in the band region."""
    if e4 is None or e0 is None or e0 < 30.0 * floor0 or e4 < 30.0 * floor4 or e0 == 0.0:
        return "絞れない"
    r = e4 / e0
    return "大きさは変わらない" if 0.5 <= r <= 2.0 else "大きくなる" if r > 2.0 else "小さくなる"


def _same_shape(n, a, b, c, dt0):
    """u_k = base + (a dt + b dt^2 + c dt^3) g with ONE shape g: the norms of the parts are scalar multiples."""
    x = (np.arange(4 * n) + 0.5) / (4 * n)
    g, base = np.sin(2 * np.pi * x) + 0.3, np.sin(6 * np.pi * x)
    return [base + (a * dt + b * dt * dt + c * dt**3) * g for dt in (dt0 / 2**k for k in range(4))]


def _synthetic(n, a_scale, b_scale, dt0, rng=None, jitter=0.0, points=None):
    points = 4 * n if points is None else points
    x = (np.arange(points) + 0.5) / points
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
    # ---- 第 2 版の追加
    def expect(name, good, text):
        nonlocal ok
        ok = ok and bool(good)
        print("%s %s  %s" % (name, "当たり" if good else "外れ", text))

    pc, pf = 32 * 32, 64 * 64
    in_a = (_synthetic(32, h1, 1.0, dt0, points=pc), _synthetic(64, h2, 1.0, dt0, points=pf))
    in_b = (_synthetic(32, 0.02, 1.0, dt0, points=pc), _synthetic(64, 0.02, 1.0, dt0, points=pf))
    ra, rb = classify(*in_a, dt0, kind="L2"), classify(*in_b, dt0, kind="L2")
    expect("(D10)", ra["word"].startswith("(a)") and abs(ra["s"] - 2.0) < 0.005 and rb["word"].startswith("(b)")
           and abs(rb["s"] - 1.0) < 0.005, "L2：%s s = %.2f、%s s = %.2f" % (ra["word"], ra["s"], rb["word"], rb["s"]))
    wts = (np.full(pc, h1 * h1), np.full(pf, h2 * h2))
    rwa, rwb = classify(*in_a, dt0, weights=wts, kind="L2"), classify(*in_b, dt0, weights=wts, kind="L2")
    expect("(D11)", rwa["word"] == ra["word"] and rwb["word"] == rb["word"] and abs(rwa["s"] / ra["s"] - 1) < 1e-12
           and abs(rwb["s"] / rb["s"] - 1) < 1e-12, "面積の重み h² でも同じ（s の相対の差 %.1e、%.1e）"
           % (abs(rwa["s"] / ra["s"] - 1), abs(rwb["s"] / rb["s"] - 1)))

    def word_from_s(s_):
        return "(a)" if s_ >= 1.6 else "(b)" if 0.7 <= s_ <= 1.4 else "(c)" if s_ < 0.7 else "線の間"

    def sum_l2(x):
        return float(np.sqrt((np.asarray(x, float) ** 2).sum()))
    m_a = sum_l2(grid_word(in_a[0], dt0)[1]) / sum_l2(grid_word(in_a[1], dt0)[1])
    m_b = sum_l2(grid_word(in_b[0], dt0)[1]) / sum_l2(grid_word(in_b[1], dt0)[1])
    expect("(D12)", word_from_s(m_a) == "(b)" and word_from_s(m_b) == "(c)",
           "変異（平均しない L2）は %s（s = %.2f）・%s（s = %.2f）" % (word_from_s(m_a), m_a, word_from_s(m_b), m_b))

    # (D13) the mutant without the b line
    def with_bump(n):
        f = _same_shape(n, 0.0, 1.0, 0.0, dt0)
        d0 = np.abs(f[0] - f[1]).max()
        x = (np.arange(4 * n) + 0.5) / (4 * n)
        f[0] = f[0] + d0 * np.cos(10 * np.pi * x)
        return f
    c13, f13 = with_bump(32), with_bump(64)
    r13 = classify(c13, f13, dt0)
    i13 = [grid_word(q, dt0)[2] for q in (c13, f13)]
    mut13 = all(i["phi"] <= 0.1 for i in i13)                    # the mutant: QUADRATIC whenever phi <= 0.1
    expect("(D13)", r13["word"].startswith("定まらない") and "UNSETTLED" in r13["word"] and mut13,
           "%s。変異（b の線なし）は %s" % (r13["word"], "(0)" if mut13 else "(0) でない"))

    # (D14) the mutant with the phi line at 0.5
    a14 = 0.3 * (3.0 / 64.0) * dt0 * 8.0 / 0.7
    c14, f14 = _same_shape(32, a14, 1.0, 0.0, dt0), _same_shape(64, a14, 1.0, 0.0, dt0)
    r14 = classify(c14, f14, dt0)
    i14 = [grid_word(q, dt0)[2] for q in (c14, f14)]
    mut14 = all(i["phi"] <= 0.5 and i["b_mismatch"] <= 0.2 for i in i14)
    expect("(D14)", r14["word"].startswith("(b)") and abs(i14[0]["phi"] - 0.30) < 0.005 and mut14,
           "%s（φ = %.2f）。変異（φ の線 0.5）は %s" % (r14["word"], i14[0]["phi"], "(0)" if mut14 else "(0) でない"))

    # (D15) the mutant that reads a(0)
    af15 = 0.02
    ac15 = 1.30 * af15 / 1.0526315789473684                       # a1 of the coarse grid = 1.30 af
    x15 = 0.24060150375939848 * ac15                               # -c dt0^2: a0 = a + 0.875 x, a1 = a + 0.21875 x
    c15 = _same_shape(32, ac15, 1.0, -x15 / dt0**2, dt0)
    f15 = _same_shape(64, af15, 1.0, 0.0, dt0)
    r15 = classify(c15, f15, dt0)
    d15 = [c15[k] - c15[k + 1] for k in range(3)]
    a0c = norm(2.0 * (4.0 * d15[1] - d15[0]) / dt0)
    s_mut = a0c / r15["info"][1]["a"]
    expect("(D15)", r15["word"].startswith("(b)") and abs(r15["s"] - 1.30) < 0.005 and word_from_s(s_mut) == "線の間"
           and abs(s_mut - 1.495) < 0.005,
           "%s（s = %.3f）。変異（a⁽⁰⁾ を使う）は %s（s = %.3f）" % (r15["word"], r15["s"], word_from_s(s_mut), s_mut))

    # (D16) the floor when the tolerance pair coincides
    tiny = _same_shape(64, 1.0e-12, 0.0, 0.0, dt0)                 # d2 = 1e-12 dt0/8 g: far below ROUND x |u3|
    fl = noise_floor(tiny[3], tiny[3])
    w16 = grid_word(tiny, dt0, floor=fl)[0]
    w16_nofloor = grid_word(tiny, dt0, floor=0.0)[0]
    expect("(D16)", w16 == "NOISE" and w16_nofloor != "NOISE" and fl > 0.0,
           "床 = %.1e、語 = %s（床の下限なしでは %s）" % (fl, w16, w16_nofloor))

    cases = [((0.05, 0.0, 1.0, 0.0), SMALL), ((0.5, 0.0, 1.0, 0.0), SAME), ((5.0, 0.0, 1.0, 0.0), SAME),
             ((0.2, 0.0, 1.0, 0.0), UNSURE), ((0.05, 0.01, 1.0, 0.0), UNSURE), ((0.5, 0.1, 1.0, 0.0), UNSURE),
             ((0.5, 0.0, 1.0, 0.1), NOBASE)]
    got17 = [size_word(*c_) for c_, _ in cases]
    expect("(D17)", got17 == [w_ for _, w_ in cases], "size_word：" + "、".join(got17))

    words = [SMALL, SAME, UNSURE, NOBASE, None]
    fixed = {(SMALL, SAME): "輸送（密度の跳びを要らない）", (SMALL, SMALL): "輸送 × 密度の跳び",
             (SAME, SMALL): "移流なしで出る × 密度の跳び", (SAME, SAME): "軸で切れない"}
    all25 = {(p_, q_): source_reading(p_, q_) for p_ in words for q_ in words}
    good18 = all(all25[k_] == v_ for k_, v_ in fixed.items()) and \
        sum(1 for k_, v_ in all25.items() if k_ not in fixed and v_ == "絞れない") == 21
    expect("(D18)", good18, "source_reading：25 通りのうち、決まった組 4、絞れない %d"
           % sum(1 for v_ in all25.values() if v_ == "絞れない"))
    # ---- 第 3 版の追加
    base = _same_shape(64, 0.02, 1.0, 0.0, dt0)
    x19 = (np.arange(256) + 0.5) / 256
    gmax = np.abs(np.sin(2 * np.pi * x19) + 0.3).max()
    want19 = abs(0.02 * 7.0 / 8.0 * dt0 + 63.0 / 64.0 * dt0**2) * gmax
    got19 = time_error(base)
    mut19 = norm(base[0] - base[1])
    expect("(D19)", abs(got19 / want19 - 1.0) < 1e-10 and abs(mut19 / want19 - 1.0) > 0.3,
           "time_error = %.6e（式 %.6e）。変異（u₀ − u₁）は %.3e" % (got19, want19, mut19))
    e0_, f0_ = time_error(base), noise_floor(base[3], base[3])
    got20 = []
    for scale in (0.05, 0.5, 0.2):
        xs = _same_shape(64, 0.02 * scale, 1.0 * scale, 0.0, dt0)
        got20.append(size_word(time_error(xs), noise_floor(xs[3], xs[3]), e0_, f0_))
    expect("(D20)", got20 == [SMALL, SAME, UNSURE], "場から大きさの語：" + "、".join(got20))
    fixed21 = {(SAME, SAME): "密度比を下げても、小さくならない（基準の 0.3 倍以上）", (SMALL, SMALL): "密度比 10 と 1000 の間で、大きくなる",
               (SMALL, SAME): "密度比 1 と 10 の間で、大きくなる"}
    all21 = {(p_, q_): scan_reading(p_, q_) for p_ in words for q_ in words}
    n21 = sum(1 for k_, v_ in all21.items() if k_ not in fixed21 and v_ == "絞れない")
    expect("(D21)", all(all21[k_] == v_ for k_, v_ in fixed21.items()) and n21 == 22, "scan_reading：決まった組 3、絞れない %d" % n21)
    c22 = [((1.0, 0.0, 1.0, 0.0), "大きさは変わらない"), ((3.0, 0.0, 1.0, 0.0), "大きくなる"), ((0.3, 0.0, 1.0, 0.0), "小さくなる"),
           ((2.0, 0.0, 1.0, 0.0), "大きさは変わらない"), ((0.5, 0.0, 1.0, 0.0), "大きさは変わらない"),
           ((1.0, 0.1, 1.0, 0.0), "絞れない"), ((1.0, 0.0, 1.0, 0.1), "絞れない"), ((None, 0.0, 1.0, 0.0), "絞れない")]
    got22 = [move_reading(*c_) for c_, _ in c22]
    expect("(D22)", got22 == [w_ for _, w_ in c22], "move_reading：" + "、".join(got22))
    c23 = [(["(b) Δt 型", "(b) Δt 型", "(b) Δt 型"], "同じ"), (["(b) Δt 型", "(a) hΔt 型"], "変わる"),
           (["(b) Δt 型", "定まらない（粗：LINEAR、細：UNSETTLED）"], "型の比べは、しない"),
           (["(b) Δt 型", "確かめられない（線の間）"], "型の比べは、しない"), (["(b) Δt 型", None], "型の比べは、しない")]
    got23 = [types_compare(c_) for c_, _ in c23]
    expect("(D23)", got23 == [w_ for _, w_ in c23], "types_compare：" + "、".join(got23))
    got24 = [size_note(0.5, 1.0), size_note(5.0, 1.0)]
    expect("(D24)", got24 == ["基準の 0.5 倍", "基準の 5 倍（基準を超える）"], "size_note：" + "、".join(got24))
    print("全て当たり" if ok else "外れあり")
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if self_test() else 1)
