"""#482 順 20 の 3 節：帯の面の提供側の値の、時間の中心化（源 (S1) と、候補 (T-1)）の小さい模型。ソルバーは動かさない。

模型  G6 の結合の模型（`prototypes/h1/g6_coupling.py` の `carried`・`band_mask`、`343_h1_candidate2.py` の `geom2`）：1 次元・周期、密度の板の一様な並進、
      内部は相の区間に切った N4c の掃過の値（時間の中心化あり）、帯（界面から 4 セル + 切れた面）は提供側の値。
      形  donor：帯の面の運ぶ値 = 提供側のセルの、ステップの始めの値（いまの形）。
          two  ：帯の面の運ぶ値 = 提供側のセルの、**半ステップだけ提供側の値で進めた値**
                 w½_i = [(m_i − ½𝓜_i) w_i + ½𝓜_{i−1} w_{i−1}] / (m_i − ½𝓜_i + ½𝓜_{i−1})（候補 (T-1)。𝓜 ≤ m なら w の凸結合 → 1 ステップも凸結合）。
読む量  同じ格子で Δt を半分にした解の差 D_k = max|w(Δt_k) − w(Δt_{k+1})|（全領域の最大。界面の始めの位置 8 通りの平均。終わりの時刻は全ての本で同じ）。
        Δt の列（a = 1）：1.953e-3・9.766e-4・4.883e-4（N = 128 で C = 0.25・0.125・0.0625、N = 256 で C = 0.5・0.25・0.125）。密度比 1e3 と 1。
        (i) Δt の向きの比 D_0/D_1。(ii) 同じ Δt での格子の向きの比 R_k = D_k(128)/D_k(256)。

2 段の実行（道具の行を、見込みの固定より前に流す）
  1 段目 `--tools`
    (T1) 一様な場は、two でも変わらない（密度比 1e3。丸め）。Σ m w の変化が丸め（two、帯 4 セル）。
    (T2) 全ての面を帯にした two（密度比 1e3、乱数 1e-3 を足した初期値、256 ステップ）：最大値が増えない（1 + 1e-12 以下）。凸結合の確かめ。
    (T3) 読む行の全ての組が有限の値で通る（値は出さない）。
  1 段目の記録（最初の実行で全て当たり）：(T1) 一様な場の変化・Σ m w の変化とも丸め。(T2) 最大値の比 1.000000000000000。(T3) 有限。
  2 段目の見込み（道具の行のコミット `fd3f0ac` の後、実行の前に固定）
    (H1) donor：N = 256 の Δt の向きの比 D_0/D_1 が [1.7, 2.4]（密度比 1e3・1 の両方）（中：帯の面の値の誤差 (h/2)(1 − C)q′ の、Δt の 1 次の項）。
    (H2) two：N = 256 の D_0/D_1 が 3.0 以上、かつ D_0 が donor の 0.3 倍以下（両方の密度比）（中）。
    (H3) donor：同じ Δt での格子の向きの比 R_0・R_1 が [0.7, 1.4]（係数が格子に依らない）（中〜弱）。
    外れが教えること：(H1) 外れ → 帯の提供側の値は、Δt の 1 次の項を作らない（(S1) の導出の誤り）。(H2) 外れ → 半ステップの提供側の値では消えない。
    (H3) が 2 に近い → (S1) の Δt の 1 次の係数は格子とともに減る（帯の端との釣り合いで小さくなる）：T2 の N = 32 → 64 の傾向と同じ側。
  2 段目の結果（固定 `ba1e753`）：**(H1)・(H2)・(H3) の全てが外れ**。
    donor：N = 256 の D_0/D_1 = 3.44（密度比 1e3）・2.65（1）。N = 128 は 1.50・1.50。R_0・R_1 = 0.63・1.44、0.76・1.34（不規則）。
    two：D_0 = 2.000e-02（donor 2.143e-02 の 0.93 倍）：**減らない**。比 3.62・2.21。
    記録：厳密解との誤差の大きさは、donor で C とともに 3.4 % 変わる（1.127e-01 → 1.165e-01）、two で 0.8 %（1.187e-01 → 1.178e-01）。
    読み（固定のとおり）：(H2) 外れ →「半ステップの提供側の値では消えない」。Δt を変えた解の差（最大のノルム）は、(S1) とは別の成分が支配している。
    原因の候補：帯の印の 2 値の切り替え（順 14：印の決め方で解が c·aΔt 変わる。この模型の提供側の帯で、N = 256・C = 0.5 の差 1.7e-02 は、上の D_0 と同じ大きさ）。

3 段目（`--blend`。見込みは実行の前に固定）：帯と内部を、界面からの距離 d（セルの数。連続の値）の重み χ でなめらかに混ぜる
    χ = 1（d ≤ 2）、0（d ≥ 6）、その間は 3 次のなめらかな階段。面の値 = χ ×（帯の値：donor か two）+ (1 − χ) ×（内部の値：界面から 2 セルで切った N4c）。
    流束の形はそのまま（面ごとに 1 つの値）なので、保存は厳密。
    道具の行 `--blend-tools`：一様な場が変わらない、Σ m w の変化が丸め、有限。
    〔最初の `--blend-tools` は外れ：密度比 1 で Σ m w が 0 に近く、相対の変化が 97 と出た。道具の物差しの誤り（Σ m w で割っていた）。Σ|m w| で割る形に直した。見込みの固定の前。〕
    直した後の記録：(T4) 一様な場 6.7e-16、Σ m w の変化 9.4e-16・2.8e-15、有限：当たり。
    3 段目の見込み（道具の行のコミット `91d25df` の後、実行の前に固定。N = 256、密度比 1e3・1 の両方）
      (J1) blend-donor の D_0 は、2 値の印の donor の D_0 の 0.5 倍以下（中：Δt を変えた解の差の主な成分は、2 値の切り替え）。
      (J2) blend-two：D_0/D_1 が 3.0 以上、かつ D_0 が blend-donor の 0.5 倍以下（中〜弱：切り替えを消した後に残るのは (S1) で、時間の中心化で消える）。
      (J3) blend-donor：D_0/D_1 が [1.7, 2.4]（弱〜中：切り替えを消すと、(S1) の Δt の 1 次が見える）。
      (J4) 混ぜる形の最大値の増え方（N = 64、256 ステップ、乱数 1e-3、密度比 1e3）が 1.05 以下（弱）。
      外れが教えること：(J1) 外れ → 2 値の切り替えは主な成分ではない（別の源）。(J2)・(J3) 外れ → 切り替えを消しても、残りは (S1) の形ではない。
      (J4) 外れ → 混ぜる形は、切れた面のほかでは提供側の凸結合でないので、有界性の手当てが要る。
    3 段目の結果（固定 `af3b0b6`）：**(J1)・(J2)・(J3) 外れ**、(J4) 当たり（最大値の増え方 1.012・1.024・1.032）。
      N = 256・密度比 1e3 の D_0：donor 2.143e-02、blend-donor 2.419e-02（1.13 倍：減らない）、blend-two 1.248e-02（blend-donor の 0.52 倍）。比 D_0/D_1 は 2.97・3.09（1e3）、2.34・1.22（1）。
      読み（固定のとおり）：「2 値の切り替えは、主な成分ではない」「切り替えを消しても、残りは (S1) の形ではない」。
    後から読んだこと（見込みではない）：同じ C の組（0.25 → 0.125）の差を N = 128 と 256 で比べると、donor 2.15・2.01、two 2.13・1.69、blend-donor 2.34・1.82、
      blend-two 1.76・1.48 倍（密度比 1e3・1）。差は「h × C の関数」に近い形。
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
GC = None
TRAVEL = 0.375
LEVELS = {128: (0.25, 0.125, 0.0625), 256: (0.5, 0.25, 0.125)}
OFFS = tuple((j + 0.37) / 8.0 for j in range(8))


def _load():
    global GC
    if GC is None:
        spec = importlib.util.spec_from_file_location("gc", HERE.parent.parent / "prototypes" / "h1" / "g6_coupling.py")
        GC = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(GC)
        GC.load(str(HERE))
    return GC


def run(args):
    n, C, form, off, ratio = args[:5]
    opts = args[5] if len(args) > 5 else {}
    gc = _load()
    M = gc.M
    k = opts.get("k", 4)
    h = 1.0 / n
    a0 = 0.2 + off * h
    b0 = a0 + 0.4
    steps = opts.get("steps")
    if steps is None:
        steps = int(round(TRAVEL * n / C))
        assert abs(steps * C / n - TRAVEL) < 1e-12, "終わりの時刻が一致しない"
    w = M.A2.exact("dual", lambda x: M.smooth(x, a0), n, ratio, a0, b0)
    if opts.get("uniform"):
        w = np.ones(n)
    if opts.get("noise"):
        w = w + opts["noise"] * np.random.default_rng(0).standard_normal(n)
    a, b = a0, b0
    mx0, mom0 = float(np.abs(w).max()), None
    mxmax, dmom = mx0, 0.0
    for _ in range(steps):
        G = M.geom2("dual", n, ratio, C, a, b)
        mm, out = G["mm"], G["out"]
        band = gc.band_mask(G, n, a, b, k) if k < n else np.ones(n, bool)
        wh = gc.carried(w, G, C, n, band, "B1")
        wb = w
        if form in ("two", "blend-two"):
            mh = mm - 0.5 * out + 0.5 * np.roll(out, 1)
            wb = (mm * w - 0.5 * out * w + 0.5 * np.roll(out * w, 1)) / mh
        if form.startswith("blend"):
            xf = (np.arange(n) + 1.5) * h
            d = np.minimum(np.abs(np.mod(xf - a + 0.5, 1.0) - 0.5), np.abs(np.mod(xf - b + 0.5, 1.0) - 0.5)) / h
            sc = np.clip((6.0 - d) / 4.0, 0.0, 1.0)
            chi = sc * sc * (3.0 - 2.0 * sc)
            win = gc.carried(w, G, C, n, gc.band_mask(G, n, a, b, 2), "B1")
            wh = np.where(G["cut"], wb, chi * wb + (1.0 - chi) * win)
        elif form == "two":
            wh = np.where(band, wb, wh)
        if mom0 is None:
            mom0, scale = float((mm * w).sum()), float(np.abs(mm * w).sum())    # 比べの物差しは Σ|m w|（Σ m w は 0 に近いことがある）
        m1 = mm - out + np.roll(out, 1)
        w = (mm * w - out * wh + np.roll(out * wh, 1)) / m1
        dmom = max(dmom, abs(float((m1 * w).sum()) - mom0) / scale)
        mxmax = max(mxmax, float(np.abs(w).max()))
        a, b = a + C * h, b + C * h
        if a >= 1.0:
            a, b = a - 1.0, b - 1.0
    tr = steps * C * h
    ex = M.A2.exact("dual", lambda x: M.smooth(x - tr, a0), n, ratio, a0 + tr, b0 + tr)
    return args[:5], w, float(np.abs(w - ex).max()), dict(mx=mxmax / mx0, dmom=dmom, tr=tr)


def tools():
    ok = {}
    _, w, _, info = run((64, 0.4, "two", 0.37, 1e3, dict(uniform=True, steps=64)))
    _, _, _, info2 = run((64, 0.4, "two", 0.37, 1e3, dict(steps=64)))
    ok["T1"] = float(np.abs(w - 1.0).max()) <= 1e-12 and info2["dmom"] <= 1e-12
    print("(T1) 一様な場の変化 %.1e、Σ m w の変化（相対）%.1e  %s" % (float(np.abs(w - 1.0).max()), info2["dmom"], "当たり" if ok["T1"] else "外れ"))
    _, w, _, info = run((64, 0.4, "two", 0.37, 1e3, dict(k=64, noise=1e-3, steps=256)))
    ok["T2"] = info["mx"] <= 1.0 + 1e-12
    print("(T2) 全ての面が帯の two：最大値の比 %.15f  %s" % (info["mx"], "当たり" if ok["T2"] else "外れ"))
    fin = True
    for form in ("donor", "two"):
        for ratio in (1e3, 1.0):
            fin &= bool(np.isfinite(run((64, 0.25, form, 0.37, ratio, dict(steps=32)))[1]).all())
    ok["T3"] = fin
    print("(T3) 通し（値は出さない）：有限 %s  %s" % (fin, "当たり" if ok["T3"] else "外れ"))
    print("道具の行：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in ok.items()))


def main(jobs):
    from concurrent.futures import ProcessPoolExecutor
    todo = [(n, C, form, off, ratio) for n in LEVELS for C in LEVELS[n] for form in ("donor", "two") for off in OFFS for ratio in (1e3, 1.0)]
    with ProcessPoolExecutor(jobs) as ex:
        res = {a: (w, e, info) for a, w, e, info in ex.map(run, todo, chunksize=2)}
    assert len({round(v[2]["tr"], 12) for v in res.values()}) == 1
    hit = {"H1": True, "H2": True, "H3": True}
    D = {}
    for ratio in (1e3, 1.0):
        for form in ("donor", "two"):
            for n in LEVELS:
                Cs = LEVELS[n]
                d = [float(np.mean([np.abs(res[(n, Cs[k], form, off, ratio)][0] - res[(n, Cs[k + 1], form, off, ratio)][0]).max() for off in OFFS])) for k in (0, 1)]
                e = [float(np.mean([res[(n, C, form, off, ratio)][1] for off in OFFS])) for C in Cs]
                D[(ratio, form, n)] = d
                print("  密度比 %g、%s、N = %d：D_0・D_1 = %.3e・%.3e（比 %.2f） ｜ 厳密解との誤差（Δt の 3 本）%s" % (ratio, form, n, d[0], d[1], d[0] / d[1], "・".join("%.3e" % a for a in e)))
            R = [D[(ratio, form, 128)][k] / D[(ratio, form, 256)][k] for k in (0, 1)]
            print("    同じ Δt での格子の向きの比 R_0・R_1 = %.2f・%.2f" % (R[0], R[1]))
            if form == "donor":
                hit["H1"] &= 1.7 <= D[(ratio, form, 256)][0] / D[(ratio, form, 256)][1] <= 2.4
                hit["H3"] &= all(0.7 <= r <= 1.4 for r in R)
            else:
                hit["H2"] &= D[(ratio, form, 256)][0] / D[(ratio, form, 256)][1] >= 3.0 and D[(ratio, form, 256)][0] <= 0.3 * D[(ratio, "donor", 256)][0]
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


def blend_tools():
    ok = {}
    _, w, _, _ = run((64, 0.4, "blend-two", 0.37, 1e3, dict(uniform=True, steps=64)))
    _, w2, _, info2 = run((64, 0.4, "blend-donor", 0.37, 1e3, dict(steps=64)))
    _, w3, _, info3 = run((64, 0.4, "blend-two", 0.37, 1.0, dict(steps=64)))
    ok["T4"] = float(np.abs(w - 1.0).max()) <= 1e-12 and max(info2["dmom"], info3["dmom"]) <= 1e-12 and bool(np.isfinite(w2).all() and np.isfinite(w3).all())
    print("(T4) 混ぜる形：一様な場の変化 %.1e、Σ m w の変化 %.1e・%.1e、有限  %s" % (float(np.abs(w - 1.0).max()), info2["dmom"], info3["dmom"], "当たり" if ok["T4"] else "外れ"))


def blend_main(jobs):
    from concurrent.futures import ProcessPoolExecutor
    forms = ("donor", "blend-donor", "blend-two")
    todo = [(n, C, form, off, ratio) for n in LEVELS for C in LEVELS[n] for form in forms for off in OFFS for ratio in (1e3, 1.0)]
    todo += [(64, 0.4, form, 0.37, 1e3, dict(noise=1e-3, steps=256)) for form in forms]
    with ProcessPoolExecutor(jobs) as ex:
        out = list(ex.map(run, todo, chunksize=2))
    res = {a: (w, e, info) for a, w, e, info in out[:-3]}
    growth = {out[-3 + i][0][2]: out[-3 + i][3]["mx"] for i in range(3)}
    hit = {"J1": True, "J2": True, "J3": True, "J4": True}
    D = {}
    for ratio in (1e3, 1.0):
        for form in forms:
            for n in LEVELS:
                Cs = LEVELS[n]
                d = [float(np.mean([np.abs(res[(n, Cs[k], form, off, ratio)][0] - res[(n, Cs[k + 1], form, off, ratio)][0]).max() for off in OFFS])) for k in (0, 1)]
                e = [float(np.mean([res[(n, C, form, off, ratio)][1] for off in OFFS])) for C in Cs]
                D[(ratio, form, n)] = d
                print("  密度比 %g、%s、N = %d：D_0・D_1 = %.3e・%.3e（比 %.2f） ｜ 厳密解との誤差 %s" % (ratio, form, n, d[0], d[1], d[0] / d[1], "・".join("%.3e" % a for a in e)))
            print("    R_0・R_1 = %.2f・%.2f" % tuple(D[(ratio, form, 128)][k] / D[(ratio, form, 256)][k] for k in (0, 1)))
        bd, bt, dn = D[(ratio, "blend-donor", 256)], D[(ratio, "blend-two", 256)], D[(ratio, "donor", 256)]
        hit["J1"] &= bd[0] <= 0.5 * dn[0]
        hit["J2"] &= bt[0] / bt[1] >= 3.0 and bt[0] <= 0.5 * bd[0]
        hit["J3"] &= 1.7 <= bd[0] / bd[1] <= 2.4
    hit["J4"] = all(growth[f] <= 1.05 for f in ("blend-donor", "blend-two"))
    print("  最大値の増え方（N = 64、256 ステップ、乱数 1e-3、密度比 1e3）：" + "  ".join("%s %.3f" % (f, growth[f]) for f in forms))
    print("まとめ：" + "  ".join("(%s) %s" % (k_, "当たり" if v_ else "外れ") for k_, v_ in hit.items()))


if __name__ == "__main__":
    if "--blend-tools" in sys.argv:
        blend_tools()
    elif "--blend" in sys.argv:
        blend_main(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 12)
    elif "--tools" in sys.argv:
        tools()
    else:
        main(int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 12)
