"""design/180（6 本目、V-5b）の追加の確かめ：`180_v5b_time_form.py` の (S3) で、P1b・P2b の「軽い相の内部」が (b) Δt 型のまま、
帯が「定まらない」だった。その Δt に比例する誤差が、どこで・どの跳びで生まれるかを、直に測る。新しい形・直しは足さない。
**予測・読みは、流す前に、このコミットに固定して push する。**

(Q) 局所の時間の誤差の次数と場所（密度比 1e3、Y5 の物性、N = 128・256、初めの値は厳密な固有モードの双対の平均）
    δ(C) = [1 ステップ（時間幅 C h）の後の値] − [半分の時間幅で 2 ステップの後の値]。同じ時刻・同じ界面の位置。
    局所の誤差が K τ^{p+1} なら、δ(C)/δ(C/2) = 2^{p+1}（局所 1 次 = 大域 1 次なら 4、局所 2 次なら 8）。
    C = 0.5・0.25・0.125 の 3 つの δ から、比を 2 つ。領域（終わりの界面から 4/128 以内 = 帯、重い相の内部、軽い相の内部）ごとの
    最大のノルム。語：比が 2 つとも [3, 5] → 「局所 1 次」、2 つとも [6.5, 9.5] → 「局所 2 次」、それ以外 → 「定まらない」。
    δ の最大が 1e-13 × max|w| 以下 → 「確かめられない（丸め）」。
    予測：(Q1) KA の重い相の内部は「局所 1 次」（中：T3）。(Q2) P1b の重い相の内部は「局所 2 次」（中）。
          (Q3) P1b の帯は「局所 1 次」（弱い〜中：帯の面は提供側の値で、自分の向きの半ステップが入らない）。
          P1b の軽い相の内部・P2b・donor は予測しない（記録）。
    読み（固定。N = 128・256 の両方で同じ語の時だけ）：
      P1b の帯が「局所 1 次」、軽い相の内部が「局所 2 次」 → 「軽い相の内部の Δt 型は、その場の源ではない（帯で生まれて伝わる、と矛盾しない）」
      P1b の軽い相の内部が「局所 1 次」 → 「軽い相の内部に、その場の局所 1 次の源がある」
      それ以外（定まらない・確かめられない・格子で語が違う） → 源の文は書かない。
(L) 跳びの種類ごとの、Δt に比例する成分の型（`180_v5b_time_form.py` の (S3) と同じ決まり：T = 0.25、Δt₀ = T/128 から 4 本、N = 128・256、
    最大のノルム〔括弧は L2〕。形は P1b・P2b・KA）
      L0  密度比 1e3・粘度比 55（Y5。(S3) の再現：同じ値になること）
      L1  密度比 1・粘度比 55（粘度の跳びだけ。帯なし：質量が一様なので、全ての面が 3 点の形）
      L2  密度比 1・粘度比 55・**帯を強制**（面の「内部」の印を、密度比 1e3 の同じ配置の物に置き換える）
      L3  密度比 1・粘度一様・帯を強制（初めの値は (S1) の滑らかな場）
      L4  密度比 1e3・粘度一様（μ_H = μ_L = 2e-3。密度の跳びと帯だけ）
      L5  密度比 10・100（Y5 の粘度）
    予測（全て弱い）：L3 の軽い相の内部（= 帯の外の、区間 [a, b) の外）は (0) か (a)。L1 は (0) か (a)。L4 の軽い相の内部は (b)。
    読み（固定）：行ごとに「軽い相の内部が (b)」＝ その行の材料だけで Δt 型が出る、「(0) か (a)」＝ 出ない。
      「定まらない」「確かめられない」の行は、どちらとも書かない。源の文は、(Q) の読みと、この表の「出る・出ない」を並べるだけで、
      表に無い組み合わせから原因を作らない。
限界   `180_v5b_time_form.py` と同じ（1 次元、1 回の掃過、一様な並進、横の速度だけ、射影なし）。
実行：python design/checks/180_v5b_light_phase.py [--workers 12]   （1〜2 分。BLAS のスレッドは 1 に固定）
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_k] = "1"

import importlib.util          # noqa: E402
import json                    # noqa: E402
import pathlib                 # noqa: E402
import sys                     # noqa: E402

import numpy as np             # noqa: E402

_here = pathlib.Path(__file__)
_spec = importlib.util.spec_from_file_location("v5b", _here.with_name("180_v5b_time_form.py"))
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

T = 0.25
Y5 = (2e-3, 2e-3 / 55.0)
ONE = (2e-3, 2e-3)
ROWS = {  # name: (ratio, props, init, forced band)
    "L0": (1e3, Y5, "mode", False), "L1": (1.0, Y5, "mode", False), "L2": (1.0, Y5, "mode", True),
    "L3": (1.0, ONE, "smooth", True), "L4": (1e3, ONE, "mode", False), "L5_10": (10.0, Y5, "mode", False),
    "L5_100": (100.0, Y5, "mode", False),
}
LFORMS = ("P1b", "P2b", "KA")
REG = ("帯", "重い相の内部", "軽い相の内部")
_orig_setup = V.setup


def _forced_setup(n, ratio, C, a, b, muH, muL):
    G = _orig_setup(n, ratio, C, a, b, muH, muL)
    G["inner"] = _orig_setup(n, 1e3, C, a, b, muH, muL)["inner"]
    return G


def job(args):
    row, n, k, form = args
    ratio, props, init, forced = ROWS[row]
    steps = 128 * 2 ** k
    V.setup = _forced_setup if forced else _orig_setup
    try:
        _, r = V.run((n, ratio, T * n / steps, steps, props, form, init))
    finally:
        V.setup = _orig_setup
    return args, r


def local(args):
    """delta(C) = one step of C h minus two steps of C h / 2, from the exact mode; max per region."""
    n, form, C = args
    ratio, props = 1e3, Y5
    h = 1.0 / n
    md = V.mode(ratio, *props)
    u0 = V.HM.dual_average(lambda x: V.shape(x, V.A0, md), n, ratio, V.A0, V.B0)
    one, _ = V.s1_step(u0, n, ratio, C, V.A0, V.B0, props, form)
    half, _ = V.s1_step(u0, n, ratio, C / 2, V.A0, V.B0, props, form)
    two, _ = V.s1_step(half, n, ratio, C / 2, V.A0 + C * h / 2, V.B0 + C * h / 2, props, form)
    d = np.abs(one - two)
    reg = V.regions(n, V.A0 + C * h, V.B0 + C * h)
    return args, {r: float(d[reg[r]].max()) for r in REG} | {"scale": float(np.abs(u0).max())}


def local_word(d3, scale):
    if max(d3) <= 1e-13 * scale:
        return "確かめられない（丸め）", []
    ra = [d3[0] / d3[1], d3[1] / d3[2]]
    if all(3.0 <= x <= 5.0 for x in ra):
        return "局所 1 次", ra
    if all(6.5 <= x <= 9.5 for x in ra):
        return "局所 2 次", ra
    return "定まらない", ra


def types(res, row, form):
    fields = {n: [res[(row, n, k, form)] for k in range(4)] for n in (128, 256)}
    if not all(r["ok"] for n in fields for r in fields[n]):
        return {reg: "（非有限）" for reg in REG}
    out = {}
    for reg in REG:
        sel = {n: V.regions(n, fields[n][0]["a"], fields[n][0]["b"])[reg] for n in (128, 256)}
        cf = [[r["u"][sel[n]] for r in fields[n]] for n in (128, 256)]
        fl = [V.DC.noise_floor(c[3], c[3]) for c in cf]
        w = {}
        for kind in ("max", "L2"):
            c = V.DC.classify(cf[0], cf[1], T / 128, floors=fl, kind=kind)
            w[kind] = c["word"] + ("（s = %.2f）" % c["s"] if "s" in c else "")
        out[reg] = "%s〔%s〕" % (w["max"], w["L2"])
    return out


def main(workers):
    from concurrent.futures import ProcessPoolExecutor
    ljobs = [(n, f, C) for n in (128, 256) for f in ("donor", "KA", "P1b", "P2b") for C in (0.5, 0.25, 0.125)]
    tjobs = [(row, n, k, f) for row in ROWS for n in (128, 256) for k in range(4) for f in LFORMS]
    with ProcessPoolExecutor(workers) as ex:
        lres = dict(ex.map(local, ljobs))
        res = dict(ex.map(job, tjobs, chunksize=2))
    rec = {"Q": {}, "L": {}}
    print("(Q) 局所の時間の誤差：δ(0.5)・δ(0.25)・δ(0.125) の最大、比、語", flush=True)
    words = {}
    for f in ("donor", "KA", "P1b", "P2b"):
        for n in (128, 256):
            for reg in REG:
                d3 = [lres[(n, f, C)][reg] for C in (0.5, 0.25, 0.125)]
                w, ra = local_word(d3, lres[(n, f, 0.5)]["scale"])
                words[(f, n, reg)] = w
                rec["Q"]["%s N=%d %s" % (f, n, reg)] = {"delta": d3, "ratios": ra, "word": w}
                print("   %-5s N=%d %s：%.2e %.2e %.2e  比 %s  %s" % (f, n, reg, *d3, " ".join("%.2f" % x for x in ra), w), flush=True)

    def both(f, reg, word):
        return words[(f, 128, reg)] == word and words[(f, 256, reg)] == word
    hit = {"Q1": both("KA", "重い相の内部", "局所 1 次"), "Q2": both("P1b", "重い相の内部", "局所 2 次"),
           "Q3": both("P1b", "帯", "局所 1 次")}
    for k, v in hit.items():
        print(k, "当たり" if v else "外れ")
    if both("P1b", "帯", "局所 1 次") and both("P1b", "軽い相の内部", "局所 2 次"):
        qread = "軽い相の内部の Δt 型は、その場の源ではない（帯で生まれて伝わる、と矛盾しない）"
    elif both("P1b", "軽い相の内部", "局所 1 次"):
        qread = "軽い相の内部に、その場の局所 1 次の源がある"
    else:
        qread = "源の文は書かない（定まらない・確かめられない・格子で語が違う）"
    print("(Q) の読み：", qread)
    rec["Q_hits"], rec["Q_reading"] = hit, qread
    print("(L) 跳びの種類ごとの型（最大〔L2〕）", flush=True)
    for row in ROWS:
        for f in LFORMS:
            t = types(res, row, f)
            rec["L"]["%s %s" % (row, f)] = t
            print("   %-6s %-4s " % (row, f) + "  ".join("%s：%s" % (reg, t[reg]) for reg in REG), flush=True)

    def good(w):
        return w.startswith("(0)") or w.startswith("(a)")
    lp = {row: rec["L"]["%s P1b" % row]["軽い相の内部"] for row in ROWS}
    lhit = {"L3": good(lp["L3"]), "L1": good(lp["L1"]), "L4": lp["L4"].startswith("(b)")}
    for k, v in lhit.items():
        print(k, "当たり" if v else "外れ", lp[k])
    rec["L_hits"] = lhit
    print("(L) の読み（P1b の軽い相の内部）：" + "、".join(
        "%s %s" % (row, "出る" if lp[row].startswith("(b)") else "出ない" if good(lp[row]) else "書かない") for row in ROWS))
    json.dump(rec, open(os.environ.get("V5B_LIGHT_OUT", os.devnull), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
